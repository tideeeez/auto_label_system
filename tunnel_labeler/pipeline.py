from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from .common import IMAGE_EXT, RunLock, connect, counts, signature, sources, validate_config, write_json
from .exporter import export_run


class Stopped(Exception):
    pass


def crop_frame(rgb, settings):
    import cv2
    h, w = rgb.shape[:2]
    roi = settings.get('crop_xyxy') or [0, 0, 1, 1]
    x1, y1 = math.floor(roi[0]*w), math.floor(roi[1]*h)
    x2, y2 = min(w, math.ceil(roi[2]*w)), min(h, math.ceil(roi[3]*h))
    crop = rgb[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if settings.get('crop_aspect') == '4:3' and abs(cw - ch*4/3) > 2:
        raise ValueError(f'Chosen crop is {cw}x{ch}, not 4:3. Set a matching rectangle; no automatic stretching is performed.')
    side = int(settings.get('max_side', 0))
    if side and max(cw, ch) > side:
        factor = side / max(cw, ch)
        crop = cv2.resize(crop, (max(1, round(cw*factor)), max(1, round(ch*factor))), interpolation=cv2.INTER_AREA)
    return crop, [x1, y1, x2, y2], [w, h]


def extract(con, cfg, source_list, update, stop):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    out = Path(cfg['output'])
    (out / 'images').mkdir(exist_ok=True)
    selected = 0
    limit = int(cfg['sampling']['max_frames'])
    for source in source_list:
        path = Path(source['path'])
        source_id = hashlib.sha256(str(path).casefold().encode('utf-8')).hexdigest()[:16]
        settings = dict(cfg['sampling'])
        settings.update({k: source[k] for k in ['crop_xyxy', 'crop_aspect'] if k in source})
        def save(rgb, frame_index, fps):
            nonlocal selected
            stop()
            frame_id = f'{source_id}_f{frame_index:09d}'
            selected += 1
            if con.execute('SELECT 1 FROM frames WHERE id=?', (frame_id,)).fetchone():
                return
            crop, crop_box, dimensions = crop_frame(rgb, settings)
            image_path = out / 'images' / (frame_id + '.jpg')
            Image.fromarray(crop).save(image_path, quality=int(settings.get('jpeg_quality', 95)))
            meta = dict(source_path=str(path), source_size=source['size'], source_mtime_ns=source['mtime_ns'],
                        source_frame=frame_index, source_fps=fps,
                        timestamp_seconds=frame_index/fps if fps else None,
                        source_dimensions=dimensions, crop_xyxy=crop_box,
                        width=crop.shape[1], height=crop.shape[0],
                        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        source_metadata=source.get('metadata', {}))
            with con:
                con.execute('INSERT INTO frames(id,image_path,meta) VALUES(?,?,?)',
                            (frame_id, str(image_path), json.dumps(meta, ensure_ascii=False)))
            update('extracting', source=str(path), current_source_frame=frame_index)
        if path.suffix.lower() in IMAGE_EXT:
            with Image.open(path) as image:
                save(np.asarray(ImageOps.exif_transpose(image).convert('RGB')), 0, None)
        else:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f'Cannot open video: {path}')
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                fps = None
            index, decoded = 0, 0
            try:
                while capture.grab():
                    stop()
                    if index % int(settings['stride']) == 0:
                        ok, bgr = capture.retrieve()
                        if not ok:
                            raise RuntimeError(f'Cannot decode sampled frame {index}: {path}')
                        save(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), index, fps)
                        decoded += 1
                        if limit and selected >= limit:
                            break
                    index += 1
                if decoded == 0:
                    raise RuntimeError(f'No readable frames: {path}')
            finally:
                capture.release()
        if limit and selected >= limit:
            break


def wait_for_gpu(cfg, update, stop):
    q = cfg['semantic']
    if q.get('device', 'cuda') == 'cpu':
        return
    minimum = int(q.get('minimum_free_gpu_mib', 9216))
    while True:
        stop()
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        device = str(q.get('device', 'cuda'))
        gpu_index = device.split(':', 1)[1] if ':' in device else '0'
        text = subprocess.check_output(['nvidia-smi', f'--id={gpu_index}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                       text=True, timeout=15, creationflags=flags)
        free = int(text.splitlines()[0].strip())
        if free >= minimum:
            return
        if not q.get('wait_for_gpu', True):
            raise RuntimeError(f'Qwen needs {minimum} MiB free; currently {free} MiB')
        update('waiting_gpu', free_gpu_mib=free, required_gpu_mib=minimum)
        for _ in range(10):
            time.sleep(1)
            stop()


def run(cfg, resume=False, stage='all'):
    validate_config(cfg)
    src = sources(cfg)
    out = Path(cfg['output'])
    fingerprint = signature(cfg, src)
    if out.exists() and any(p.name != 'pipeline.log' for p in out.iterdir()) and not resume:
        raise ValueError('Output is nonempty. Use a new directory or --resume with unchanged configuration.')
    if stage not in ['all', 'extract'] and not (out / 'run.json').is_file():
        raise ValueError('Extract inputs first; later stages need an existing run and --resume.')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with RunLock(out / '.pipeline.lock'):
        run_file = out / 'run.json'
        if run_file.exists():
            old = json.loads(run_file.read_text(encoding='utf-8'))
            if old['signature'] != fingerprint:
                raise ValueError('Configuration, source files or pipeline code changed; choose a new output directory.')
            # Detect changed/deleted exported inputs before using cached inference.
            temp = connect(out)
            try:
                for row in temp.execute('SELECT image_path,meta FROM frames'):
                    path = Path(row['image_path'])
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(row['meta'])['image_sha256']:
                        raise ValueError(f'Extracted image changed: {path}')
            finally:
                temp.close()
        else:
            if resume:
                raise ValueError('Cannot resume: run.json is missing')
            write_json(run_file, {'signature': fingerprint, 'config': cfg, 'sources': src, 'created_at': started})
        con = connect(out)
        with con:
            con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)',
                        ('apply_policy', cfg['semantic']['apply_policy']))
            con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)',
                        ('class_ids', json.dumps([c['id'] for c in cfg['classes']])))
        def update(status, **extra):
            data = dict(status=status, elapsed_seconds=round(time.time()-started, 1),
                        updated_at=time.time(), **counts(con, cfg), **extra)
            write_json(out / 'progress.json', data)
            print(json.dumps(data, ensure_ascii=False), flush=True)
        def stop():
            if (out / 'STOP').exists():
                raise Stopped('Stop requested. Remove STOP before resuming.')
        try:
            stop()
            if stage in ['all', 'extract']:
                update('extracting')
                extract(con, cfg, src, update, stop)
            if stage in ['all', 'detect']:
                import numpy as np
                from PIL import Image
                from .detector import Detector
                rows = con.execute('SELECT * FROM frames WHERE detected=0 ORDER BY id').fetchall()
                if rows:
                    update('loading_detection')
                    detector = Detector(cfg['detection'], cfg['classes'])
                    try:
                        for row in rows:
                            stop()
                            with Image.open(row['image_path']) as image:
                                detections = detector.detect(np.asarray(image.convert('RGB')))
                            with con:
                                for ordinal, detection in enumerate(detections):
                                    object_id = f"{row['id']}_o{ordinal:04d}"
                                    con.execute('INSERT INTO objects(id,frame_id,ordinal,detection) VALUES(?,?,?,?)',
                                                (object_id, row['id'], ordinal, json.dumps(detection, ensure_ascii=False)))
                                con.execute('UPDATE frames SET detected=1 WHERE id=?', (row['id'],))
                            update('detecting', image=row['id'])
                    finally:
                        detector.close()
                        del detector
                        gc.collect()
            if stage in ['all', 'review'] and cfg['semantic']['enabled']:
                from .semantic import SemanticReviewer
                rows = con.execute('SELECT o.*,f.image_path FROM objects o JOIN frames f ON f.id=o.frame_id WHERE semantic IS NULL ORDER BY o.id').fetchall()
                if rows:
                    items_all = [dict(json.loads(r['detection']), id=r['id'], image_path=r['image_path']) for r in rows]
                    if cfg['semantic'].get('temporal', {}).get('enabled', False):
                        from .temporal import TemporalEvidenceProvider
                        metadata = {r['image_path']: json.loads(r['meta'])
                                    for r in con.execute('SELECT image_path,meta FROM frames')}
                        update('preparing_temporal', temporal_prepared=0, temporal_total=len(items_all))
                        with TemporalEvidenceProvider(cfg['semantic'], metadata, out) as provider:
                            for index, item in enumerate(items_all):
                                stop()
                                item['temporal_evidence'] = provider.for_item(item)
                                update('preparing_temporal', temporal_prepared=index+1, temporal_total=len(items_all))
                    wait_for_gpu(cfg, update, stop)
                    update('loading_semantic')
                    reviewer = SemanticReviewer(cfg['semantic'], cfg['classes'])
                    try:
                        batch_size = int(cfg['semantic']['batch_size'])
                        for offset in range(0, len(items_all), batch_size):
                            stop()
                            items = items_all[offset:offset+batch_size]
                            results = reviewer.review(items)
                            if len(results) != len(items) or [r['id'] for r in results] != [r['id'] for r in items]:
                                raise RuntimeError('Semantic result IDs do not match batch')
                            with con:
                                for result in results:
                                    auto = cfg['semantic']['apply_policy'] == 'auto_consistent' and result['decision'] == 'change'
                                    action = 'auto_accept' if auto else None
                                    if cfg['semantic']['apply_policy'] == 'qwen_final':
                                        if result['decision'] in ['keep', 'change'] and result.get('target_presence') == 'yes':
                                            action = 'qwen_accept'
                                        elif result['decision'] == 'delete' and result.get('target_presence') == 'no':
                                            action = 'qwen_delete'
                                    con.execute('UPDATE objects SET semantic=?,review_action=? WHERE id=?',
                                                (json.dumps(result, ensure_ascii=False), action, result['id']))
                            update('semantic_review')
                    finally:
                        reviewer.close()
                        del reviewer
                        gc.collect()
            update('exporting')
            summary = export_run(con, cfg)
            if stage != 'all':
                status = 'stage_complete'
            else:
                status = 'waiting_review' if summary['pending_review'] else 'complete'
            update(status, stage=stage)
            return summary
        except (Stopped, KeyboardInterrupt) as exc:
            export_run(con, cfg, previews=False)
            update('stopped', message=str(exc))
            return counts(con, cfg)
        except Exception as exc:
            update('failed', message=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            con.close()
