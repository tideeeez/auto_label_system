"""CPU tests for temporal identity continuity and non-destructive evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler.temporal import TemporalEvidenceProvider


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='temporal_cpu_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, disappear=None, static=False):
        path = self.root/'source.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (200, 120))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(81)
        target = rng.integers(20, 230, (22, 28, 3), dtype=np.uint8)
        images = []
        for frame in range(30):
            rgb = np.full((120, 200, 3), 40, np.uint8)
            x = 35 if static else 25+frame*2
            if disappear is None or frame < disappear:
                rgb[45:67, x:x+28] = target
            # Similar-looking distractor is separate from the candidate. A
            # broken identity chain must not search for and adopt this object.
            rgb[45:67, 145:173] = target
            images.append(rgb)
            writer.write(rgb[:, :, ::-1].copy())
        writer.release()
        current = self.root/'current.jpg'
        Image.fromarray(images[5]).save(current, quality=95)
        stat = path.stat()
        meta = {'source_path': str(path), 'source_frame': 5, 'source_fps': 10.0,
                'source_size': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns,
                'crop_xyxy': [0, 0, 200, 120], 'width': 200, 'height': 120}
        item = {'id': 'test_candidate', 'image_path': str(current),
                'box_xyxy': [35, 45, 63, 67], 'class_id': 7, 'class_name': 'truck'}
        return current, meta, item

    def provider(self, current, meta, **config):
        provider = TemporalEvidenceProvider({'offset_seconds': [.4, .8, 1.2], **config},
                                            {str(current): meta}, self.root/'output')
        self.addCleanup(provider.close)
        return provider

    def test_continuous_track_identity_hashes_and_original_unchanged(self):
        current, meta, item = self.fixture()
        original = current.read_bytes()
        result = self.provider(current, meta).for_item(item)
        self.assertEqual(result['status'], 'available')
        self.assertTrue(result['reliable'])
        after = [v for v in result['views'] if v['offset_seconds'] > 0]
        self.assertTrue(after)
        for view in after:
            expected_x = 25+view['frame_index']*2
            self.assertLess(abs(view['box_xyxy'][0]-expected_x), 2.5)
            self.assertLess(view['box_xyxy'][2], 120)
            self.assertEqual(hashlib.sha256(Path(view['image_path']).read_bytes()).hexdigest(), view['image_sha256'])
            self.assertEqual(hashlib.sha256(Path(view['context_path']).read_bytes()).hexdigest(), view['context_sha256'])
            self.assertEqual(view['enhancement'], 'none')
        self.assertEqual(original, current.read_bytes())
        self.assertTrue(Path(result['record_path']).is_file())
        self.assertFalse(result['association_is_semantic_confirmation'])
        self.assertNotIn('class_id', json.dumps(result))

    def test_disappearance_stops_chain_without_switching_to_similar_vehicle(self):
        current, meta, item = self.fixture(disappear=10)
        result = self.provider(current, meta).for_item(item)
        self.assertTrue(any(v['offset_seconds'] > 0 for v in result['views']))
        self.assertTrue(all(v['frame_index'] < 10 for v in result['views']))
        self.assertTrue(any(r.get('direction') == 1 for r in result['rejected']))
        self.assertTrue(all(v['box_xyxy'][2] < 100 for v in result['views']))

    def test_stationary_candidate_never_means_non_target(self):
        current, meta, item = self.fixture(static=True)
        result = self.provider(current, meta).for_item(item)
        self.assertEqual(result['status'], 'available')
        self.assertFalse(result['stationary_is_non_target'])
        self.assertNotIn('decision', result)
        self.assertTrue(all(v['displacement_from_original'] < 1 for v in result['views']))

    def test_missing_video_metadata_is_unavailable_not_background(self):
        current, meta, item = self.fixture()
        meta.pop('source_fps')
        result = self.provider(current, meta).for_item(item)
        self.assertFalse(result['reliable'])
        self.assertEqual(result['views'], [])
        self.assertEqual(result['rejected'][0]['reason'], 'video_source_metadata_unavailable')
        self.assertNotIn('decision', result)

    def test_changed_source_is_rejected(self):
        current, meta, item = self.fixture()
        meta['source_size'] += 1
        result = self.provider(current, meta).for_item(item)
        self.assertEqual(result['status'], 'unavailable')
        self.assertFalse(result['reliable'])
        self.assertIn('size differs', result['rejected'][0]['detail'])

    def test_large_box_does_not_seek_small_vehicle_inside_background(self):
        current, meta, item = self.fixture()
        item['box_xyxy'] = [0, 0, 199, 119]
        result = self.provider(current, meta).for_item(item)
        self.assertEqual(result['views'], [])
        self.assertEqual(result['rejected'][0]['reason'], 'large_background_candidate_not_tracked')


if __name__ == '__main__':
    unittest.main()
