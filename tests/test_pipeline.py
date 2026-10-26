"""CPU regression tests for data safety, resume, export and review journaling.

Run with: python -m unittest discover -s tests -p test_pipeline.py -v
NumPy, Pillow and PyYAML are needed; model packages and CUDA are not loaded.
"""
import contextlib
import copy
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler import common, exporter, pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="autolabel_cpu_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "output"
        self.model = self.root / "model"
        self.model.mkdir()
        self.cfg = {
            "inputs": [{"path": str(self.source)}], "output": str(self.output),
            "classes": [{"id": 0, "name": "car", "prompts": ["car"], "definition": "car"},
                        {"id": 1, "name": "truck", "prompts": ["truck"], "definition": "truck"}],
            "sampling": {"stride": 10, "max_frames": 0, "max_side": 0,
                         "jpeg_quality": 95, "crop_xyxy": None, "crop_aspect": None},
            "detection": {"device": "cpu", "dino_model": str(self.model),
                          "sam2_repo": str(self.model), "sam2_checkpoint": str(self.model),
                          "box_threshold": 0.3, "text_threshold": 0.25, "nms_iou": 0.5,
                          "max_objects": 50, "min_mask_pixels": 4},
            "semantic": {"enabled": False, "device": "cpu", "model_path": str(self.model),
                         "batch_size": 4, "recheck_batch_size": 2, "apply_policy": "review"},
            "export": {"previews": False, "review_flush_count": 25},
        }
        # Input-image extraction needs only the cv2 import, unless it resizes.
        self.fake_cv2 = types.SimpleNamespace()

    def image(self, name="a.jpg", size=(40, 30)):
        path = self.source / name
        Image.new("RGB", size, (80, 100, 120)).save(path)
        return path

    def database(self):
        self.output.mkdir(exist_ok=True)
        con = common.connect(self.output)
        self.addCleanup(con.close)
        return con

    def frame(self, con, name="f0", detected=1):
        images = self.output / "images"
        images.mkdir(exist_ok=True)
        path = images / (name + ".jpg")
        Image.new("RGB", (40, 30)).save(path)
        meta = {"width": 40, "height": 30, "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with con:
            con.execute("INSERT INTO frames VALUES (?,?,?,?)", (name, str(path), json.dumps(meta), detected))
        return name

    def object(self, con, frame_id="f0", ordinal=0, change=True):
        object_id = f"{frame_id}_o{ordinal:04d}"
        det = {"box_xyxy": [4, 5, 20, 25], "dino_box_xyxy": [4, 5, 20, 25],
               "class_id": 0, "class_name": "car", "score": 0.8,
               "sam_score": 0.1, "mask_rle": None, "mask_area": 0,
               "flags": ["sam_empty_keep_dino"]}
        semantic = {"id": object_id, "decision": "change" if change else "keep", "proposed_class_id": 1 if change else 0}
        with con:
            con.execute("INSERT INTO objects(id,frame_id,ordinal,detection,semantic) VALUES (?,?,?,?,?)",
                        (object_id, frame_id, ordinal, json.dumps(det), json.dumps(semantic)))
        return object_id

    def test_source_directory_may_not_contain_output(self):
        self.image()
        self.cfg["output"] = str(self.source / "derived")
        with self.assertRaisesRegex(ValueError, "inside an input"):
            common.sources(self.cfg)

    def test_duplicate_input_paths_are_collapsed(self):
        path = self.image()
        self.cfg["inputs"].append({"path": str(path)})
        self.assertEqual(len(common.sources(self.cfg)), 1)

    def test_signature_changes_with_config_or_source_identity(self):
        self.image()
        src = common.sources(self.cfg)
        original = common.signature(self.cfg, src)
        changed = copy.deepcopy(self.cfg)
        changed["sampling"]["stride"] = 20
        self.assertNotEqual(original, common.signature(changed, src))
        altered = copy.deepcopy(src)
        altered[0]["mtime_ns"] += 1
        self.assertNotEqual(original, common.signature(self.cfg, altered))

    def test_image_limit_is_global_and_resume_does_not_add_frames(self):
        for index in range(4):
            self.image(f"{index}.jpg")
        self.cfg["sampling"]["max_frames"] = 2
        con = self.database()
        src = common.sources(self.cfg)
        with patch.dict(sys.modules, {"cv2": self.fake_cv2}):
            pipeline.extract(con, self.cfg, src, lambda *a, **k: None, lambda: None)
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.output / "images").iterdir()}
            pipeline.extract(con, self.cfg, src, lambda *a, **k: None, lambda: None)
        self.assertEqual(common.counts(con)["images"], 2)
        self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.output / "images").iterdir()})

    def test_video_stride_then_images_share_global_limit(self):
        video = self.source / "a.mp4"
        video.write_bytes(b"fake video read by CPU test capture")
        for name in ["b.jpg", "c.jpg", "d.jpg"]:
            self.image(name)
        class Capture:
            def __init__(self, path): self.index = -1
            def isOpened(self): return True
            def get(self, prop): return 25
            def grab(self):
                self.index += 1
                return self.index < 25
            def retrieve(self): return True, np.full((30, 40, 3), self.index, dtype=np.uint8)
            def release(self): pass
        fake = types.SimpleNamespace(VideoCapture=Capture, CAP_PROP_FPS=5, COLOR_BGR2RGB=4,
                                     cvtColor=lambda frame, _: frame[:, :, ::-1].copy())
        self.cfg["sampling"]["max_frames"] = 5
        con = self.database()
        with patch.dict(sys.modules, {"cv2": fake}):
            pipeline.extract(con, self.cfg, common.sources(self.cfg), lambda *a, **k: None, lambda: None)
        metadata = [json.loads(row[0]) for row in con.execute("SELECT meta FROM frames")]
        self.assertEqual(len(metadata), 5)
        self.assertEqual(sorted(m["source_frame"] for m in metadata if m["source_path"].endswith(".mp4")), [0, 10, 20])

    def test_crop_43_validates_without_stretching(self):
        rgb = np.zeros((90, 160, 3), dtype=np.uint8)
        with patch.dict(sys.modules, {"cv2": self.fake_cv2}):
            crop, box, original = pipeline.crop_frame(rgb, {"crop_xyxy": [0.125, 0, 0.875, 1], "crop_aspect": "4:3"})
            self.assertEqual(crop.shape, (90, 120, 3))
            self.assertEqual(box, [20, 0, 140, 90])
            self.assertEqual(original, [160, 90])
            with self.assertRaises(ValueError):
                pipeline.crop_frame(rgb, {"crop_aspect": "4:3"})

    def test_undetected_frames_are_not_negative_training_samples(self):
        con = self.database()
        self.frame(con, "pending", detected=0)
        self.frame(con, "negative", detected=1)
        exporter.export_run(con, self.cfg)
        self.assertFalse((self.output / "labels" / "pending.txt").exists())
        self.assertEqual((self.output / "labels" / "negative.txt").read_text(), "")
        coco = json.loads((self.output / "annotations.coco.json").read_text())
        self.assertEqual([r["file_name"] for r in coco["images"]], ["images/negative.jpg"])
        manifest = [json.loads(x) for x in (self.output / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual({x["id"]: x["detected"] for x in manifest}, {"pending": False, "negative": True})

    def test_sam_fallback_is_exported_and_semantics_change_only_class(self):
        con = self.database()
        self.frame(con)
        obj = self.object(con)
        exporter.export_run(con, self.cfg)
        original = (self.output / "labels" / "f0.txt").read_text().split()
        self.assertEqual(original[0], "0")
        self.assertEqual((self.output / "labels_suggested" / "f0.txt").read_text().split()[0], "1")
        exporter.save_decisions(con, self.cfg, [{"id": obj, "action": "accept"}])
        exporter.export_run(con, self.cfg)
        corrected = (self.output / "labels" / "f0.txt").read_text().split()
        self.assertEqual(corrected[0], "1")
        self.assertEqual(original[1:], corrected[1:])
        coco = json.loads((self.output / "annotations.coco.json").read_text())
        self.assertEqual(coco["annotations"][0]["bbox"], [4, 5, 16, 20])
        self.assertNotIn("segmentation", coco["annotations"][0])

    def test_25_decisions_are_durable_and_duplicate_click_is_idempotent(self):
        con = self.database()
        self.frame(con)
        ids = [self.object(con, ordinal=i) for i in range(25)]
        for i, obj in enumerate(ids):
            pending = exporter.save_decisions(con, self.cfg, [{"id": obj, "action": "accept"}])
            self.assertEqual(pending, i + 1)
        pending = exporter.save_decisions(con, self.cfg, [{"id": ids[-1], "action": "accept"}])
        self.assertEqual(pending, 25)
        other = common.connect(self.output)
        try:
            self.assertEqual(other.execute("SELECT count(*) FROM audit").fetchone()[0], 25)
        finally:
            other.close()
        exporter.export_run(con, self.cfg)
        self.assertEqual(con.execute("SELECT value FROM settings WHERE key='exported_audit_seq'").fetchone()[0], "25")

    def test_export_snapshot_does_not_acknowledge_newer_decision(self):
        con = self.database()
        self.frame(con)
        obj = self.object(con)
        other = common.connect(self.output)
        original_write = exporter.atomic_text
        changed = []
        def interleaved_write(path, text):
            if not changed and Path(path).parent.name == "labels":
                exporter.save_decisions(other, self.cfg, [{"id": obj, "action": "accept"}])
                changed.append(True)
            return original_write(path, text)
        try:
            with patch.object(exporter, "atomic_text", side_effect=interleaved_write):
                exporter.export_run(con, self.cfg)
            self.assertEqual((self.output / "labels" / "f0.txt").read_text().split()[0], "0")
            self.assertEqual(con.execute("SELECT value FROM settings WHERE key='exported_audit_seq'").fetchone()[0], "0")
            self.assertEqual(con.execute("SELECT max(seq) FROM audit").fetchone()[0], 1)
            exporter.export_run(con, self.cfg)
            self.assertEqual((self.output / "labels" / "f0.txt").read_text().split()[0], "1")
        finally:
            other.close()

    def test_pipeline_resume_skips_completed_inference_and_preserves_source(self):
        source = self.image()
        source_bytes = source.read_bytes()
        calls = []
        class FakeDetector:
            def __init__(self, *args): pass
            def detect(self, rgb): calls.append(1); return []
            def close(self): pass
        with patch.dict(sys.modules, {"cv2": self.fake_cv2, "tunnel_labeler.detector": types.SimpleNamespace(Detector=FakeDetector)}):
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.run(self.cfg)
                pipeline.run(self.cfg, resume=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(source.read_bytes(), source_bytes)
        progress = json.loads((self.output / "progress.json").read_text())
        self.assertEqual(progress["status"], "complete")
        self.assertEqual(progress["images"], progress["detected_images"])

    def test_changed_extracted_image_blocks_resume(self):
        self.image()
        with patch.dict(sys.modules, {"cv2": self.fake_cv2}), contextlib.redirect_stdout(io.StringIO()):
            pipeline.run(self.cfg, stage="extract")
            exported = next((self.output / "images").glob("*.jpg"))
            exported.write_bytes(b"tampered extracted copy")
            with self.assertRaisesRegex(ValueError, "Extracted image changed"):
                pipeline.run(self.cfg, resume=True, stage="extract")

    def test_partial_stage_never_reports_complete(self):
        self.image()
        with patch.dict(sys.modules, {"cv2": self.fake_cv2}), contextlib.redirect_stdout(io.StringIO()):
            pipeline.run(self.cfg, stage="extract")
        progress = json.loads((self.output / "progress.json").read_text())
        self.assertEqual(progress["status"], "stage_complete")
        self.assertEqual(progress["detected_images"], 0)

    def test_failed_detection_is_atomic_and_reports_failure(self):
        self.image()
        class FakeDetector:
            def __init__(self, *args): pass
            def detect(self, rgb): raise RuntimeError("model failure")
            def close(self): pass
        with patch.dict(sys.modules, {"cv2": self.fake_cv2, "tunnel_labeler.detector": types.SimpleNamespace(Detector=FakeDetector)}):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "model failure"):
                pipeline.run(self.cfg)
        con = common.connect(self.output)
        try:
            self.assertEqual(common.counts(con)["detected_images"], 0)
            self.assertEqual(common.counts(con)["objects"], 0)
        finally:
            con.close()
        self.assertEqual(json.loads((self.output / "progress.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
