"""CPU tests of presence verification, legacy behavior and no-prior prompting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler.taxonomy import (
    BROAD_VAN_CLASSES, BROAD_VAN_PROMPT, DEFAULT_CLASSES, build_prompt,
    decide, decide_verified, normalized_result, uses_broad_van_semantics,
)
from tunnel_labeler.semantic import SemanticReviewer


def answer(presence="yes", category="car", readability="limited", **changes):
    data = dict(target_presence=presence, **{"class": category}, body_type="sedan",
                readability=readability, alternative="none", evidence="Visible wheels windshield and car body")
    if presence == "no":
        data.update(body_type="road_sign", evidence="Stationary roadside sign without vehicle structure")
    data.update(changes)
    return normalized_result(json.dumps(data), mode="verify_classify")


class VerifyClassifyTests(unittest.TestCase):
    def test_exact_original_eight_class_ids(self):
        self.assertEqual([(x["id"], x["name"]) for x in DEFAULT_CLASSES], list(enumerate(
            ["bus", "bicycle", "car", "motorcycle", "person", "rider", "train", "truck"])))

    def test_two_limited_structural_answers_can_assign_final_class(self):
        yes = answer()
        self.assertEqual(decide_verified("truck", yes, yes)[:2], ("change", "car"))
        self.assertEqual(decide_verified("car", yes, yes)[:2], ("keep", "car"))

    def test_background_must_be_confirmed_twice(self):
        no = answer("no", "unknown")
        self.assertEqual(decide_verified("bus", no, no)[:2], ("delete", None))
        self.assertEqual(decide_verified("bus", no)[:2], ("uncertain", None))

    def test_no_guess_for_conflicts_or_dark_unreadable(self):
        yes, no = answer(), answer("no", "unknown")
        for pair in [(yes, no), (no, yes), (yes, answer(category="truck")),
                     (yes, answer(readability="unreadable")),
                     (yes, answer(alternative="truck")),
                     (no, answer("no", "unknown", readability="unreadable"))]:
            self.assertEqual(decide_verified("car", *pair)[:2], ("uncertain", None))

    def test_presence_class_contradictions_cannot_delete_or_assign(self):
        for data in [answer("no", "car"), answer("yes", "unknown"),
                     answer("uncertain", "unknown"), answer("maybe", "car")]:
            self.assertEqual(decide_verified("truck", data, data)[:2], ("uncertain", None))

    def test_missing_presence_is_not_inferred_from_class(self):
        raw = json.dumps({"class": "car", "body_type": "sedan", "readability": "clear",
                          "alternative": "none", "evidence": "Visible car body"})
        result = normalized_result(raw, mode="verify_classify")
        self.assertEqual(result["target_presence"], "uncertain")
        self.assertEqual(decide_verified("truck", result, result)[0], "uncertain")

    def test_missing_evidence_does_not_pass(self):
        result = answer(evidence="")
        self.assertEqual(decide_verified("truck", result, result)[0], "uncertain")

    def test_original_five_class_semantics_are_explicitly_retained(self):
        self.assertTrue(uses_broad_van_semantics(BROAD_VAN_CLASSES))
        self.assertFalse(uses_broad_van_semantics(DEFAULT_CLASSES))
        self.assertEqual(build_prompt(BROAD_VAN_CLASSES), BROAD_VAN_PROMPT)
        raw = '{"class":"truck","body_type":"pickup","readability":"clear","alternative":"none","evidence":"Visible open bed"}'
        legacy = normalized_result(raw, [x["name"] for x in BROAD_VAN_CLASSES], True)
        self.assertEqual(legacy["class_name"], "van")
        self.assertEqual(decide("car", legacy, legacy)[:2], ("change", "van"))
        eight = normalized_result(raw, broad_van=False)
        self.assertEqual(eight["class_name"], "truck")

    def test_all_candidates_rechecked_and_detector_class_not_in_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.jpg"
            Image.new("RGB", (100, 80), (120, 120, 120)).save(path)
            reviewer = SemanticReviewer({"model_path": tmp, "mode": "verify_classify"}, DEFAULT_CLASSES)
            items = [{"id": "a", "image_path": str(path), "box_xyxy": [20, 20, 60, 60],
                      "class_id": 2, "class_name": "car"}]
            calls = []
            def predict(requests, variant, size):
                calls.append((variant, list(requests[0])))
                self.assertNotIn("class_name", requests[0])
                self.assertNotIn("class_id", requests[0])
                return [{**answer(), "seconds": .1}]
            with patch.object(reviewer, "_ensure_model"), patch.object(reviewer, "_predict", side_effect=predict):
                rows = reviewer.review(items)
            self.assertEqual([x[0] for x in calls], ["primary", "refined"])
            self.assertEqual(rows[0]["target_presence"], "yes")
            self.assertEqual(rows[0]["proposed_class_id"], 2)
            self.assertFalse(rows[0]["original_class_supplied"])
            self.assertEqual(rows[0]["evidence"]["crop_xyxy"], (20, 20, 60, 60))
            self.assertIn("框外附近车辆", reviewer.prompt)

    def test_invalid_mode_fails_before_loading_weights(self):
        with self.assertRaises(ValueError):
            SemanticReviewer({"model_path": ".", "mode": "anything"}, DEFAULT_CLASSES)


if __name__ == "__main__":
    unittest.main()
