"""CPU regressions for verified-target export; no model or CUDA imports."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler import common, exporter


class QwenExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='qwen_verified_export_')
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.classes = ['bus', 'bicycle', 'car', 'motorcycle', 'person', 'rider', 'train', 'truck']
        self.cfg = dict(output=str(self.output),
                        classes=[dict(id=i, name=n) for i, n in enumerate(self.classes)],
                        semantic=dict(enabled=True, mode='verify_classify', apply_policy='qwen_final'),
                        export=dict(previews=False, review_flush_count=25))
        self.con = common.connect(self.output)
        self.addCleanup(self.con.close)

    def frame(self, name='f0', detected=1):
        path = self.output / 'images' / (name + '.jpg')
        path.parent.mkdir(exist_ok=True)
        Image.new('RGB', (100, 100)).save(path)
        with self.con:
            self.con.execute('INSERT INTO frames VALUES (?,?,?,?)',
                             (name, str(path), json.dumps(dict(width=100, height=100)), detected))
        return name

    def obj(self, frame='f0', ordinal=0, original=2, proposed=2, decision='keep',
            presence='yes', box=None, score=0.8, checked=True):
        identifier = f'{frame}_o{ordinal:04d}'
        det = dict(class_id=original, class_name=self.classes[original], score=score,
                   box_xyxy=box or [10, 10, 50, 50], mask_rle=None)
        sem = dict(id=identifier, decision=decision, target_presence=presence,
                   proposed_class_id=proposed) if checked else None
        with self.con:
            self.con.execute('INSERT INTO objects(id,frame_id,ordinal,detection,semantic) VALUES(?,?,?,?,?)',
                             (identifier, frame, ordinal, json.dumps(det), json.dumps(sem) if sem else None))
        return identifier

    def read(self, filename):
        return (self.output / filename).read_text(encoding='utf-8')

    def records(self):
        return [json.loads(line) for line in self.read('annotations.jsonl').splitlines()]

    def valid_config(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['inputs'] = []
        for cls in cfg['classes']:
            cls.update(prompts=[cls['name']], definition=cls['name'])
        cfg['sampling'] = dict(stride=10, max_frames=30, max_side=0, crop_xyxy=None, crop_aspect=None)
        cfg['detection'] = dict(box_threshold=0.3, text_threshold=0.25, nms_iou=0.5,
                                max_objects=50, min_mask_pixels=4,
                                dino_model=str(self.output), sam2_repo=str(self.output),
                                sam2_checkpoint=str(self.output))
        cfg['semantic'].update(batch_size=4, recheck_batch_size=2, model_path=str(self.output))
        return cfg

    def test_explicit_class_review_mode_is_compatible(self):
        cfg = self.valid_config()
        cfg['semantic'].update(mode='class_review', apply_policy='review')
        common.validate_config(cfg, check_inputs=False)

    def test_omitted_mode_retains_legacy_class_review_default(self):
        cfg = self.valid_config()
        cfg['semantic'].pop('mode')
        cfg['semantic']['apply_policy'] = 'auto_consistent'
        common.validate_config(cfg, check_inputs=False)

    def test_unsupported_classify_alias_is_rejected(self):
        cfg = self.valid_config()
        cfg['semantic'].update(mode='classify', apply_policy='review')
        with self.assertRaisesRegex(ValueError, 'class_review or verify_classify'):
            common.validate_config(cfg, check_inputs=False)

    def test_qwen_final_rejects_legacy_actions_without_mutation(self):
        self.frame()
        object_id = self.obj(original=7, proposed=2, decision='change')
        for action in ['accept', 'keep']:
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, 'legacy accept/keep'):
                exporter.save_decisions(self.con, self.cfg, [dict(id=object_id, action=action)])
        self.assertIsNone(self.con.execute('SELECT review_action FROM objects WHERE id=?', (object_id,)).fetchone()[0])
        self.assertEqual(self.con.execute('SELECT count(*) FROM audit').fetchone()[0], 0)

    def test_background_removed_but_original_and_audit_record_kept(self):
        self.frame()
        self.obj(decision='delete', presence='no', proposed=None, original=0)
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(self.read('labels/f0.txt'), '')
        self.assertTrue(self.read('labels_original/f0.txt').startswith('0 '))
        record, = self.records()
        self.assertEqual(record['final_status'], 'deleted')
        self.assertIsNone(record['class_id'])
        self.assertFalse(record['retained'])
        self.assertEqual(json.loads(self.read('annotations.coco.json'))['annotations'], [])
        self.assertEqual(summary['deleted'], 1)
        self.assertEqual(summary['final_objects'], 0)
        self.assertEqual(self.read('training-ready.txt'), 'images/f0.jpg\n')

    def test_qwen_class_applied_and_geometry_unchanged_without_manual_accept(self):
        self.frame()
        self.obj(original=7, proposed=2, decision='change')
        exporter.export_run(self.con, self.cfg)
        original = self.read('labels_original/f0.txt').split()
        final = self.read('labels/f0.txt').split()
        self.assertEqual((original[0], final[0]), ('7', '2'))
        self.assertEqual(original[1:], final[1:])
        self.assertEqual(self.records()[0]['class_name'], 'car')
        self.assertEqual(common.counts(self.con)['pending_review'], 0)

    def test_uncertain_frame_not_ready_and_unknown_not_exported_as_detector_class(self):
        self.frame()
        self.obj(ordinal=0, proposed=None, decision='uncertain', presence='uncertain')
        self.obj(ordinal=1, box=[60, 60, 80, 80])
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(len(self.read('labels/f0.txt').splitlines()), 1)
        self.assertEqual(len(self.read('labels_original/f0.txt').splitlines()), 2)
        self.assertEqual(self.read('training-ready.txt'), '')
        self.assertEqual(self.read('pending.txt'), 'images/f0.jpg\n')
        self.assertEqual(json.loads(self.read('annotations.training-ready.coco.json'))['images'], [])
        self.assertEqual(summary['pending_images'], 1)
        self.assertEqual(summary['pending_review'], 1)
        self.assertEqual(self.records()[0]['final_status'], 'uncertain')

    def test_unchecked_and_invalid_final_class_remain_pending(self):
        self.frame('unchecked')
        self.obj(frame='unchecked', checked=False)
        self.frame('invalid')
        self.obj(frame='invalid', proposed=99)
        exporter.export_run(self.con, self.cfg)
        self.assertEqual(self.read('training-ready.txt'), '')
        self.assertEqual(len(self.read('pending.txt').splitlines()), 2)
        states = {r['image_id']: r['final_status'] for r in self.records()}
        self.assertEqual(states, {'unchecked': 'unchecked', 'invalid': 'uncertain'})

    def test_same_qwen_class_deduplicated_regardless_of_detector_class(self):
        self.frame()
        first = self.obj(ordinal=0, original=0, proposed=7, decision='change', score=0.7)
        winner = self.obj(ordinal=1, original=7, proposed=7, score=0.9)
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(len(self.read('labels/f0.txt').splitlines()), 1)
        by_id = {r['id']: r for r in self.records()}
        self.assertEqual(by_id[first]['duplicate_of'], winner)
        self.assertEqual(by_id[first]['final_status'], 'duplicate')
        self.assertTrue(by_id[winner]['retained'])
        self.assertEqual(summary['duplicates_removed'], 1)

    def test_different_final_classes_keep_rider_and_cycle_overlap(self):
        self.frame()
        self.obj(ordinal=0, original=5, proposed=5)
        self.obj(ordinal=1, original=1, proposed=1)
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(len(self.read('labels/f0.txt').splitlines()), 2)
        self.assertEqual(summary['duplicates_removed'], 0)

    def test_nested_small_object_is_not_suppressed_by_unrelated_large_box(self):
        self.frame()
        self.obj(ordinal=0, box=[10, 10, 90, 90], score=0.9)
        self.obj(ordinal=1, box=[20, 20, 40, 40], score=0.8)
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(summary['final_objects'], 2)

    def test_contained_near_size_duplicate_uses_iomin_and_area_ratio(self):
        self.frame()
        self.obj(ordinal=0, box=[10, 10, 50, 50], score=0.9)
        self.obj(ordinal=1, box=[10, 10, 40, 40], score=0.8)
        summary = exporter.export_run(self.con, self.cfg)
        self.assertEqual(summary['final_objects'], 1)
        self.assertEqual(summary['duplicates_removed'], 1)

    def test_partial_detection_does_not_create_false_negative_label(self):
        self.frame('unfinished', detected=0)
        self.frame('empty', detected=1)
        exporter.export_run(self.con, self.cfg)
        self.assertFalse((self.output / 'labels/unfinished.txt').exists())
        self.assertEqual(self.read('pending.txt'), 'images/unfinished.jpg\n')
        self.assertEqual(self.read('training-ready.txt'), 'images/empty.jpg\n')

    def test_delete_requires_explicit_no_not_uncertain(self):
        self.frame()
        self.obj(decision='delete', presence='uncertain', proposed=None)
        exporter.export_run(self.con, self.cfg)
        self.assertEqual(self.records()[0]['final_status'], 'uncertain')
        self.assertEqual(self.read('training-ready.txt'), '')


if __name__ == '__main__':
    unittest.main()
