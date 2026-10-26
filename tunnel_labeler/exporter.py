"""Export original, proposed and accepted labels without changing source data."""
import json
import sqlite3
import time
from pathlib import Path

from .common import RunLock, atomic_text, counts, object_disposition, suppress_duplicates, write_json


def resolved_class(detection, semantic, action, suggested=False):
    if semantic and semantic['decision'] == 'change' and (suggested or action in ['accept', 'auto_accept']):
        candidate = semantic.get('proposed_class_id')
        if candidate is not None:
            return int(candidate)
    return int(detection['class_id'])


def yolo_line(class_id, box, width, height):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f'Invalid exported bounding box: {box} in {width}x{height}')
    return f'{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}'


def export_run(con, cfg, *, previews=None):
    # Decisions may be saved while an export is running. Export one coherent
    # SQLite snapshot, and never mark a newer decision as already exported.
    with RunLock(Path(cfg['output']) / '.export.lock'):
        snapshot = sqlite3.connect(':memory:')
        snapshot.row_factory = sqlite3.Row
        try:
            con.backup(snapshot)
            result = _export_snapshot(snapshot, cfg, previews=previews)
            seq = snapshot.execute('SELECT value FROM settings WHERE key=?', ('exported_audit_seq',)).fetchone()[0]
            with con:
                con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', ('exported_audit_seq', seq))
                con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)',
                            ('apply_policy', cfg['semantic']['apply_policy']))
                con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)',
                            ('class_ids', json.dumps([c['id'] for c in cfg['classes']])))
            return result
        finally:
            snapshot.close()


def _export_snapshot(con, cfg, *, previews=None):
    import yaml
    output = Path(cfg['output'])
    classes = cfg['classes']
    names = {c['id']: c['name'] for c in classes}
    policy = cfg['semantic']['apply_policy']
    qwen_final = policy == 'qwen_final'
    records, queue, uncertainties, manifest = [], [], [], []
    ready_paths, pending_paths = [], []
    coco = {'info': {'pipeline': 'GroundingDINO+SAM2+Qwen', 'category_id_offset': 1},
            'images': [], 'annotations': [],
            'categories': [{'id': c['id'] + 1, 'name': c['name']} for c in classes]}
    for image_id, frame in enumerate(con.execute('SELECT * FROM frames ORDER BY id'), 1):
        meta = json.loads(frame['meta'])
        if not frame['detected']:
            manifest.append(dict(meta, id=frame['id'], image_path=frame['image_path'],
                                 detected=False, objects=None, training_ready=False,
                                 final_objects=0, uncertain_objects=0, unchecked_objects=0))
            pending_paths.append('images/' + Path(frame['image_path']).name)
            continue
        width, height = meta['width'], meta['height']
        label_sets = {k: [] for k in ['labels', 'labels_original', 'labels_suggested']}
        objects = []
        for row in con.execute('SELECT * FROM objects WHERE frame_id=? ORDER BY ordinal', (frame['id'],)):
            det = json.loads(row['detection'])
            sem = json.loads(row['semantic']) if row['semantic'] else None
            disposition = object_disposition(det, sem, row['review_action'], policy, set(names))
            record = dict(id=row['id'], image_id=frame['id'], image_path=frame['image_path'],
                          detection=det, semantic=sem, review_action=row['review_action'],
                          **disposition)
            record['class_name'] = names[record['class_id']] if record['retained'] else None
            objects.append(record)
        if qwen_final:
            suppress_duplicates(objects)
        frame_uncertain = sum(o['final_status'] == 'uncertain' for o in objects)
        frame_unchecked = sum(o['final_status'] == 'unchecked' for o in objects)
        ready = not (frame_uncertain or frame_unchecked) if qwen_final else True
        relative_image = 'images/' + Path(frame['image_path']).name
        (ready_paths if ready else pending_paths).append(relative_image)
        coco['images'].append({'id': image_id, 'file_name': relative_image,
                               'width': width, 'height': height, 'training_ready': ready})
        for record in objects:
            det, sem = record['detection'], record['semantic']
            records.append(record)
            label_sets['labels_original'].append(yolo_line(det['class_id'], det['box_xyxy'], width, height))
            if qwen_final:
                if record['retained']:
                    line = yolo_line(record['class_id'], det['box_xyxy'], width, height)
                    label_sets['labels'].append(line)
                    label_sets['labels_suggested'].append(line)
                if record['final_status'] in ['uncertain', 'unchecked']:
                    queue.append(record)
            else:
                proposed_id = resolved_class(det, sem, record['review_action'], suggested=True)
                label_sets['labels'].append(yolo_line(record['class_id'], det['box_xyxy'], width, height))
                label_sets['labels_suggested'].append(yolo_line(proposed_id, det['box_xyxy'], width, height))
                if sem and sem['decision'] == 'change' and record['review_action'] is None:
                    queue.append(record)
            if (qwen_final and record['final_status'] in ['uncertain', 'unchecked']) or (
                    not qwen_final and sem and sem['decision'] == 'uncertain'):
                uncertainties.append(record)
            if not record['retained']:
                continue
            x1, y1, x2, y2 = det['box_xyxy']
            ann = dict(id=len(coco['annotations']) + 1, image_id=image_id, category_id=record['class_id'] + 1,
                       bbox=[x1, y1, x2-x1, y2-y1], area=(x2-x1)*(y2-y1), iscrowd=0)
            if det.get('mask_rle'):
                ann['segmentation'] = det['mask_rle']
                ann['area'] = det['mask_area']
            coco['annotations'].append(ann)
        for folder, lines in label_sets.items():
            atomic_text(output / folder / (frame['id'] + '.txt'), '\n'.join(lines) + ('\n' if lines else ''))
        manifest.append(dict(meta, id=frame['id'], image_path=frame['image_path'],
                             detected=bool(frame['detected']), objects=len(objects),
                             training_ready=ready, final_objects=sum(o['retained'] for o in objects),
                             uncertain_objects=frame_uncertain, unchecked_objects=frame_unchecked))
        if (cfg['export'].get('previews') if previews is None else previews) and frame['detected']:
            from PIL import Image, ImageDraw
            with Image.open(frame['image_path']) as image:
                image = image.convert('RGB')
                draw = ImageDraw.Draw(image)
                for obj in objects:
                    if not obj['retained']:
                        continue
                    box = obj['detection']['box_xyxy']
                    draw.rectangle(box, outline='#28df85', width=max(2, image.width // 500))
                    draw.text((box[0]+2, max(0, box[1]-14)), obj['class_name'], fill='#28df85', stroke_width=1, stroke_fill='black')
                (output / 'previews').mkdir(exist_ok=True)
                image.save(output / 'previews' / (frame['id'] + '.jpg'), quality=90)
    atomic_text(output / 'classes.txt', '\n'.join(c['name'] for c in classes) + '\n')
    write_json(output / 'class_definitions.json', classes)
    for filename, values in [('annotations.jsonl', records), ('manifest.jsonl', manifest),
                             ('review_queue.jsonl', queue), ('uncertain.jsonl', uncertainties)]:
        atomic_text(output / filename, ''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values))
    write_json(output / 'annotations.coco.json', coco)
    if qwen_final:
        atomic_text(output / 'training-ready.txt', ''.join(path + '\n' for path in ready_paths))
        atomic_text(output / 'pending.txt', ''.join(path + '\n' for path in pending_paths))
        ready_ids = {i['id'] for i in coco['images'] if i['training_ready']}
        ready_coco = dict(coco, images=[i for i in coco['images'] if i['id'] in ready_ids],
                          annotations=[a for a in coco['annotations'] if a['image_id'] in ready_ids])
        write_json(output / 'annotations.training-ready.coco.json', ready_coco)
        atomic_text(output / 'EXPORT_NOTES.txt',
                    '当前流程：GroundingDINO + SAM2 给出候选框，千问判断目标存在性与最终类别。\n'
                    'labels_original：所有原候选。labels 与 labels_suggested：只含千问已确认目标，经同类别去重后的最终标签。\n'
                    '删除的背景框、去重框和未确定框均保留在 annotations.jsonl，可追溯原因与原始预测。\n'
                    '不确定框暂不输出到最终 labels；这不是背景判定。含不确定框的图片列入 pending.txt，不能按完整标注使用。\n'
                    'training-ready.txt：本轮所有候选都已得到明确结论的图片；路径相对于本结果目录。\n'
                    'annotations.coco.json 含已检测图片及当前确定框，可能包含标注尚不完整的 pending 图片。\n'
                    'annotations.training-ready.coco.json 仅含 training-ready.txt 中图片及其最终标签。\n'
                    'training-ready 表示候选审核完整，不代表人工确认或保证检测器没有漏检；当前目录未划分训练、验证、测试集。\n'
                    '同类别去重：IoU >= 0.65，或交集/较小框面积 >= 0.95 且大小框面积比 >= 0.4；保留 DINO 分数较高的候选框。\n')
    atomic_text(output / 'dataset.template.yaml', yaml.safe_dump(
        {'path': str(output), 'train': '', 'val': '', 'test': '', 'names': names}, allow_unicode=True,
    ))
    summary = dict(counts(con, cfg), exported_at=time.time(),
                   semantic_enabled=cfg['semantic']['enabled'],
                   apply_policy=cfg['semantic']['apply_policy'],
                   models=['GroundingDINO Tiny', 'SAM2.1 Large', 'Qwen3-VL-8B-Instruct'] if cfg['semantic']['enabled'] else ['GroundingDINO Tiny', 'SAM2.1 Large'])
    if qwen_final:
        summary.update(final_objects=sum(r['retained'] for r in records),
                       deleted=sum(r['final_status'] == 'deleted' for r in records),
                       duplicates_removed=sum(r['final_status'] == 'duplicate' for r in records),
                       pending_review=len(uncertainties), training_ready_images=len(ready_paths),
                       pending_images=len(pending_paths), semantic_mode=cfg['semantic'].get('mode'))
    write_json(output / 'summary.json', summary)
    latest = con.execute('SELECT coalesce(max(seq),0) FROM audit').fetchone()[0]
    con.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', ('exported_audit_seq', str(latest)))
    con.commit()
    return summary


def save_decisions(con, cfg, decisions):
    if cfg['semantic'].get('apply_policy') == 'qwen_final':
        raise ValueError('qwen_final applies verified Qwen labels automatically; legacy accept/keep actions are unsupported')
    names = {c['id'] for c in cfg['classes']}
    for decision in decisions:
        if decision.get('action') not in ['keep', 'accept']:
            raise ValueError('Action must be keep or accept')
        row = con.execute('SELECT semantic,review_action FROM objects WHERE id=?', (decision['id'],)).fetchone()
        if row is None or not row['semantic']:
            raise ValueError('Unknown or unchecked object')
        sem = json.loads(row['semantic'])
        if sem['decision'] != 'change' or sem.get('proposed_class_id') not in names:
            raise ValueError('Only explicit class-change proposals can be accepted/rejected')
    # Journal each click immediately; expensive aggregate files are flushed every 25.
    with con:
        for decision in decisions:
            row = con.execute('SELECT review_action FROM objects WHERE id=?', (decision['id'],)).fetchone()
            if row['review_action'] == decision['action']:
                continue
            con.execute('UPDATE objects SET review_action=?,reviewed_at=? WHERE id=?',
                        (decision['action'], time.time(), decision['id']))
            con.execute('INSERT INTO audit(object_id,action,created) VALUES (?,?,?)',
                        (decision['id'], decision['action'], time.time()))
    latest = con.execute('SELECT coalesce(max(seq),0) FROM audit').fetchone()[0]
    previous = con.execute('SELECT value FROM settings WHERE key=?', ('exported_audit_seq',)).fetchone()
    pending = latest - (int(previous[0]) if previous else 0)
    return pending
