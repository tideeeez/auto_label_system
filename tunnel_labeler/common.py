from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXT = {'.mp4', '.avi', '.mov', '.mkv', '.ts', '.m4v', '.wmv'}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.{time.time_ns()}.tmp')
    temp.write_text(text, encoding='utf-8')
    os.replace(temp, path)


def load_config(path):
    import yaml
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be an object')
    workspace = str(APP_ROOT.parent)
    def expand(value):
        if isinstance(value, str):
            return value.replace('${workspace}', workspace)
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value
    cfg = expand(cfg)
    def absolute(value):
        p = Path(value).expanduser()
        return str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    cfg['output'] = absolute(cfg['output'])
    cfg['inputs'] = [dict(v, path=absolute(v['path'])) if isinstance(v, dict)
                     else {'path': absolute(v)} for v in cfg.get('inputs', [])]
    for key in ['dino_model', 'sam2_repo', 'sam2_checkpoint']:
        cfg['detection'][key] = absolute(cfg['detection'][key])
    cfg['semantic']['model_path'] = absolute(cfg['semantic']['model_path'])
    return cfg


def validate_config(cfg, check_inputs=True):
    classes = cfg['classes']
    if not classes or [c['id'] for c in classes] != list(range(len(classes))):
        raise ValueError('Class IDs must be consecutive from zero')
    names = [c['name'] for c in classes]
    if len(set(names)) != len(names) or any(not re.fullmatch(r'[a-z][a-z0-9_ -]*', n) for n in names):
        raise ValueError('Class names must be unique lowercase English names')
    for c in classes:
        if not c.get('prompts') or not all(isinstance(p, str) and p.strip() for p in c['prompts']):
            raise ValueError('Each class needs nonempty GroundingDINO prompts')
        if not c.get('definition'):
            raise ValueError('Each class needs a semantic definition')
    s = cfg['sampling']
    if int(s['stride']) < 1 or int(s['max_frames']) < 0 or int(s['max_side']) < 0:
        raise ValueError('Invalid stride or frame/size limit')
    if not 1 <= int(s.get('jpeg_quality', 95)) <= 100:
        raise ValueError('JPEG quality must be between 1 and 100')
    validate_crop(s.get('crop_xyxy'))
    if s.get('crop_aspect') not in [None, '4:3']:
        raise ValueError('crop_aspect must be null or 4:3')
    d = cfg['detection']
    if any(not 0 < float(d[k]) <= 1 for k in ['box_threshold', 'text_threshold', 'nms_iou']):
        raise ValueError('Detection thresholds must be in (0,1]')
    if int(d['max_objects']) < 1 or int(d['min_mask_pixels']) < 1:
        raise ValueError('Object and mask limits must be positive')
    q = cfg['semantic']
    if min(int(q['batch_size']), int(q['recheck_batch_size'])) < 1:
        raise ValueError('Qwen batch sizes must be positive')
    if q.get('apply_policy') not in ['review', 'auto_consistent', 'qwen_final']:
        raise ValueError('apply_policy must be review, auto_consistent or qwen_final')
    if q.get('mode', 'class_review') not in ['class_review', 'verify_classify']:
        raise ValueError('semantic.mode must be class_review or verify_classify')
    if q.get('apply_policy') == 'qwen_final' and (
            not q.get('enabled') or q.get('mode') != 'verify_classify'):
        raise ValueError('qwen_final requires enabled semantic.mode=verify_classify')
    temporal = q.get('temporal', {})
    if not isinstance(temporal, dict):
        raise ValueError('semantic.temporal must be a mapping')
    if temporal.get('enabled'):
        if q.get('mode') != 'verify_classify':
            raise ValueError('Temporal verification requires semantic.mode=verify_classify')
        offsets = temporal.get('offset_seconds', [.4, .8, 1.6, 2.4, 3.2])
        if not isinstance(offsets, list) or not offsets or any(not 0 < float(v) <= 30 for v in offsets):
            raise ValueError('Temporal offsets must be positive seconds no greater than 30')
        if int(temporal.get('step_frames', 2)) < 1 or int(temporal.get('max_views_per_direction', 2)) < 1:
            raise ValueError('Temporal step and view counts must be positive')
    if int(cfg['export']['review_flush_count']) < 1:
        raise ValueError('review_flush_count must be positive')
    if check_inputs and not cfg['inputs']:
        raise ValueError('Set inputs in the config or pass --input')
    for item in cfg['inputs']:
        validate_crop(item.get('crop_xyxy'))
        if check_inputs and not Path(item['path']).exists():
            raise FileNotFoundError(item['path'])
    for k in ['dino_model', 'sam2_repo', 'sam2_checkpoint']:
        if not Path(d[k]).exists():
            raise FileNotFoundError(f'{k}: {d[k]}')
    if q.get('enabled') and not Path(q['model_path']).is_dir():
        raise FileNotFoundError(q['model_path'])


def validate_crop(crop):
    if crop is None:
        return
    if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
        raise ValueError('crop_xyxy must be normalized [left,top,right,bottom] within [0,1]')


def sources(cfg):
    out, seen = [], set()
    target = Path(cfg['output']).resolve()
    for item in cfg['inputs']:
        p = Path(item['path']).resolve()
        if p.is_dir() and (p == target or p in target.parents):
            raise ValueError('Output cannot be inside an input directory')
        paths = sorted(p.rglob('*')) if p.is_dir() else [p]
        for file in paths:
            if not file.is_file() or file.suffix.lower() not in VIDEO_EXT | IMAGE_EXT:
                continue
            key = str(file.resolve()).casefold()
            if key in seen:
                continue
            seen.add(key)
            st = file.stat()
            out.append(dict(item, path=str(file.resolve()), size=st.st_size,
                            mtime_ns=st.st_mtime_ns))
    if not out:
        raise ValueError('No supported videos or images found')
    return out


def signature(cfg, source_list):
    # Include configuration, input identities, and code to reject mixed-version resumes.
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((APP_ROOT / 'tunnel_labeler').glob('*.py'))}
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for name in ['torch', 'torchvision', 'transformers', 'bitsandbytes', 'SAM-2']:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    model_files = []
    roots = [Path(cfg['detection']['dino_model']), Path(cfg['semantic']['model_path'])]
    candidates = [Path(cfg['detection']['sam2_checkpoint'])]
    for root in roots:
        candidates.extend(root.glob('*.json'))
        candidates.extend(root.glob('*.safetensors'))
    for path in sorted(candidates):
        if path.is_file():
            st = path.stat()
            model_files.append([str(path), st.st_size, st.st_mtime_ns,
                                hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix == '.json' else None])
    return hashlib.sha256(json.dumps([cfg, source_list, code, packages, model_files], sort_keys=True,
                                    ensure_ascii=False).encode('utf-8')).hexdigest()


def connect(output):
    con = sqlite3.connect(Path(output) / 'state.sqlite3', timeout=30)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA foreign_keys=ON')
    con.executescript('''
      CREATE TABLE IF NOT EXISTS frames (
        id TEXT PRIMARY KEY, image_path TEXT NOT NULL, meta TEXT NOT NULL,
        detected INTEGER NOT NULL DEFAULT 0);
      CREATE TABLE IF NOT EXISTS objects (
        id TEXT PRIMARY KEY, frame_id TEXT NOT NULL REFERENCES frames(id),
        ordinal INTEGER NOT NULL, detection TEXT NOT NULL, semantic TEXT,
        review_action TEXT, reviewed_at REAL);
      CREATE TABLE IF NOT EXISTS audit (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, object_id TEXT NOT NULL,
        action TEXT NOT NULL, created REAL NOT NULL);
      CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS objects_frame ON objects(frame_id,ordinal);
    ''')
    return con


class RunLock:
    def __init__(self, path):
        self.path = Path(path)
    def __enter__(self):
        self.handle = self.path.open('a+b')
        self.handle.seek(0)
        if self.path.stat().st_size == 0:
            self.handle.write(b'0')
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError('Another process is writing this run')
        return self
    def __exit__(self, *exc):
        self.handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        self.handle.close()


def object_disposition(detection, semantic, action, policy, allowed_ids=None):
    """Resolve one candidate without ever treating an unknown as background."""
    if policy != 'qwen_final':
        cls = int(detection['class_id'])
        if semantic and semantic.get('decision') == 'change' and action in ['accept', 'auto_accept']:
            if semantic.get('proposed_class_id') is not None:
                cls = int(semantic['proposed_class_id'])
        return dict(final_status='retained', retained=True, class_id=cls,
                    duplicate_of=None, final_reason='original_or_accepted_review')
    state, cls, reason = 'unchecked', None, 'semantic_not_run'
    if semantic:
        decision = semantic.get('decision')
        presence = semantic.get('target_presence')
        candidate = semantic.get('proposed_class_id')
        valid_id = isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0
        if allowed_ids is not None:
            valid_id = valid_id and candidate in allowed_ids
        if decision == 'delete' and presence == 'no':
            state, reason = 'deleted', 'qwen_confirmed_non_target'
        elif decision in ['keep', 'change'] and presence == 'yes' and valid_id:
            state, cls, reason = 'retained', candidate, 'qwen_confirmed_target_and_class'
        else:
            state, reason = 'uncertain', 'qwen_unresolved_presence_or_class'
    return dict(final_status=state, retained=state == 'retained', class_id=cls,
                duplicate_of=None, final_reason=reason)


def suppress_duplicates(records):
    """Same-frame, same-Qwen-class suppression; never merge rider and cycle."""
    retained = []
    # Confidence only selects geometry among candidates already confirmed by
    # Qwen. It never votes on presence or class. The ID breaks exact-score ties.
    candidates = sorted((r for r in records if r['retained']),
                        key=lambda r: (-float(r['detection'].get('score', 0)), r['id']))
    for record in candidates:
        a = record['detection']['box_xyxy']
        area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
        for previous in retained:
            if record['class_id'] != previous['class_id']:
                continue
            b = previous['detection']['box_xyxy']
            area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
            inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            if not min(area_a, area_b):
                continue
            iou = inter / (area_a + area_b - inter)
            iomin = inter / min(area_a, area_b)
            ratio = min(area_a, area_b) / max(area_a, area_b)
            if iou >= 0.65 or (iomin >= 0.95 and ratio >= 0.4):
                record.update(final_status='duplicate', retained=False, class_id=None,
                              class_name=None, duplicate_of=previous['id'],
                              final_reason='same_qwen_class_overlapping_candidate',
                              duplicate_overlap=dict(iou=iou, intersection_over_min=iomin, area_ratio=ratio))
                break
        else:
            retained.append(record)
    return records


def counts(con, cfg=None):
    total, detected = con.execute('SELECT count(*),coalesce(sum(detected),0) FROM frames').fetchone()
    objects, reviewed = con.execute('SELECT count(*),count(semantic) FROM objects').fetchone()
    policy_row = con.execute("SELECT value FROM settings WHERE key='apply_policy'").fetchone()
    policy = cfg['semantic']['apply_policy'] if cfg else (policy_row[0] if policy_row else 'review')
    ids_row = con.execute("SELECT value FROM settings WHERE key='class_ids'").fetchone()
    allowed_ids = {c['id'] for c in cfg['classes']} if cfg else (set(json.loads(ids_row[0])) if ids_row else None)
    pending, uncertain, changed, applied, deleted, confirmed = 0, 0, 0, 0, 0, 0
    per_frame = {}
    for row in con.execute('SELECT id,frame_id,detection,semantic,review_action FROM objects ORDER BY frame_id,ordinal'):
        result = json.loads(row['semantic']) if row['semantic'] else None
        if result and result['decision'] == 'change':
            changed += 1
            pending += row['review_action'] is None and policy != 'qwen_final'
        if policy != 'qwen_final':
            uncertain += bool(result and result['decision'] == 'uncertain')
        applied += row['review_action'] in ['accept', 'auto_accept', 'qwen_accept']
        if policy == 'qwen_final':
            det = json.loads(row['detection'])
            disposition = object_disposition(det, result, row['review_action'], policy, allowed_ids)
            deleted += disposition['final_status'] == 'deleted'
            confirmed += disposition['retained']
            uncertain += disposition['final_status'] == 'uncertain'
            pending += disposition['final_status'] in ['uncertain', 'unchecked']
            per_frame.setdefault(row['frame_id'], []).append(dict(id=row['id'], detection=det, **disposition))
    duplicates = final_objects = pending_images = ready_images = 0
    if policy == 'qwen_final':
        for frame in con.execute('SELECT id,detected FROM frames'):
            records = suppress_duplicates(per_frame.get(frame['id'], []))
            unresolved = any(r['final_status'] in ['uncertain', 'unchecked'] for r in records)
            duplicates += sum(r['final_status'] == 'duplicate' for r in records)
            final_objects += sum(r['retained'] for r in records)
            ready_images += bool(frame['detected'] and not unresolved)
            pending_images += bool(not frame['detected'] or unresolved)
    result = dict(images=total, detected_images=detected, objects=objects,
                semantic_done=reviewed, change_suggestions=changed,
                pending_review=pending, uncertain=uncertain, accepted=applied)
    if policy == 'qwen_final':
        result.update(deleted=deleted, qwen_confirmed_objects=confirmed,
                      duplicates_removed=duplicates, final_objects=final_objects,
                      training_ready_images=ready_images, pending_images=pending_images)
    return result
