"""Create isolated, explicitly synthetic browser-test data; never runs a model."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from tunnel_labeler.common import connect, counts, load_config, write_json
from tunnel_labeler.exporter import export_run
from tunnel_labeler.taxonomy import BROAD_VAN_CLASSES


def inspect(output):
    con = connect(output)
    try:
        audits = [dict(row) for row in con.execute('SELECT * FROM audit ORDER BY seq')]
        return {'counts': counts(con), 'audit': audits,
                'exported_seq': con.execute("SELECT value FROM settings WHERE key='exported_audit_seq'").fetchone()[0]}
    finally:
        con.close()


def create(output):
    from PIL import Image, ImageDraw
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Fixture output already exists; choose a fresh test directory')
    (output / 'images').mkdir(parents=True)
    cfg = load_config(APP / 'configs/default.yaml')
    # This regression exercises the historical manual class-review workflow.
    # Its synthetic car(0)->van(1) proposals must not inherit evolving defaults.
    cfg['classes'] = copy.deepcopy(BROAD_VAN_CLASSES)
    cfg['semantic']['mode'] = 'class_review'
    cfg['semantic']['apply_policy'] = 'review'
    cfg['output'] = str(output)
    cfg['inputs'] = []
    cfg['export']['previews'] = False
    write_json(output / 'run.json', {'signature': 'SYNTHETIC_BROWSER_FIXTURE_NO_MODEL_RUN',
                                    'config': cfg, 'sources': [], 'created_at': time.time()})
    con = connect(output)
    try:
        with con:
            for index in range(42):
                identifier = f'fixture_{index:03d}'
                image = Image.new('RGB', (960, 720), '#c7d5d7')
                draw = ImageDraw.Draw(image)
                draw.polygon([(0, 260), (210, 50), (430, 220), (700, 30), (960, 250), (960, 720), (0, 720)], fill='#697c72')
                draw.rectangle((180, 220, 780, 720), fill='#737b7e')
                draw.rounded_rectangle((220, 145, 740, 680), radius=180, fill='#b2b4a4')
                draw.rounded_rectangle((260, 185, 700, 680), radius=150, fill='#15222c')
                draw.polygon([(340, 390), (620, 390), (910, 720), (50, 720)], fill='#8f9595')
                draw.line([(480, 420), (480, 720)], fill='#e4dbb3', width=6)
                box = [542, 422, 687, 563]
                draw.rounded_rectangle(tuple(box), radius=14, fill='#d4d9d6', outline='#273640', width=3)
                draw.rectangle((555, 435, 674, 485), fill='#3c596a')
                draw.rectangle((551, 522, 677, 544), fill='#afb7b7')
                draw.rectangle((552, 553, 576, 578), fill='#24323a')
                draw.rectangle((652, 553, 676, 578), fill='#24323a')
                draw.text((24, 20), f'SYNTHETIC UI TEST / {identifier}', fill='#142631')
                image_path = output / 'images' / (identifier + '.jpg')
                image.save(image_path, quality=92)
                image.close()
                meta = {'width': 960, 'height': 720, 'source_video': 'SYNTHETIC_UI_FIXTURE',
                        'frame_index': index * 10, 'image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest()}
                detection = {'class_id': 0, 'class_name': 'car', 'box_xyxy': box, 'score': .9}
                primary = {'class_name': 'van', 'body_type': 'microvan', 'readability': 'clear',
                           'alternative': 'none', 'evidence': 'SYNTHETIC TEST: enclosed tall body', 'parse_error': None}
                semantic = {'id': identifier + '_o0000', 'original_class_id': 0, 'original_class_name': 'car',
                            'proposed_class_id': 1, 'proposed_class_name': 'van', 'decision': 'change',
                            'primary': primary, 'recheck': primary, 'reason': '界面测试数据，不代表模型判断。', 'seconds': .01}
                if index == 40:
                    semantic.update(decision='keep', proposed_class_id=0, proposed_class_name='car')
                if index == 41:
                    semantic.update(decision='uncertain', proposed_class_id=None, proposed_class_name=None)
                con.execute('INSERT INTO frames VALUES(?,?,?,?)',
                            (identifier, str(image_path), json.dumps(meta), 1))
                con.execute('INSERT INTO objects(id,frame_id,ordinal,detection,semantic) VALUES(?,?,?,?,?)',
                            (semantic['id'], identifier, 0, json.dumps(detection), json.dumps(semantic)))
        export_run(con, cfg, previews=False)
        write_json(output / 'progress.json', {'status': 'waiting_review', 'elapsed_seconds': 12,
                                            'updated_at': time.time(), **counts(con)})
    finally:
        con.close()
    return {'output': str(output), 'synthetic': True, 'proposals': 40}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    print(json.dumps(inspect(args.output) if args.inspect else create(args.output), ensure_ascii=False))
