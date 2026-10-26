"""CPU regression checks for dark-target deletion and temporal identity gates."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler.taxonomy import DEFAULT_CLASSES, decide_temporal, decide_verified, normalized_result, vehicle_structure_evidence
from tunnel_labeler.semantic import SemanticReviewer


def response(presence="yes", category="car", **changes):
    data = dict(target_presence=presence, **{"class": category}, body_type="sedan",
                readability="limited", alternative="none", evidence="Wheels windshield and compact connected body")
    if presence == "no":
        data.update(body_type="road_sign", evidence="Visible sign lettering with connected roadside pole")
    data.update(changes)
    result = normalized_result(json.dumps(data), mode="verify_classify")
    return {**result, "seconds": .1}


def temporal(presence="yes", category="car", **changes):
    changes.setdefault("candidate_coverage", "whole_object" if presence == "yes" else "background")
    return response(presence, category, same_target=True,
                    continuity_evidence="Continuous matching cabin and body silhouette across the tracked sequence", **changes)


class TemporalSemanticTests(unittest.TestCase):
    def test_light_only_whole_object_self_report_cannot_recover_vehicle(self):
        unknown = response("uncertain", "unknown", readability="unreadable", evidence="Only bright spot")
        for evidence in ("bright circular headlight, dark body outline", "two bright headlights and dark vehicle body",
                         "dark vehicle silhouette with lights", "Bright spots, no windshield visible"):
            light = temporal(evidence=evidence)
            self.assertEqual(decide_temporal("person", unknown, unknown, light, light,
                                            reliable_association=True, risky=True)[0], "uncertain")

    def test_recovered_vehicle_needs_components_in_both_temporal_answers(self):
        unknown = response("uncertain", "unknown", readability="limited")
        clear = temporal(evidence="Front grille, headlights, windshield, side mirrors visible")
        light = temporal(evidence="Bright headlight and dark body outline")
        self.assertEqual(decide_temporal("bus", unknown, unknown, clear, clear,
                                        reliable_association=True, risky=True)[:2], ("change", "car"))
        self.assertEqual(decide_temporal("bus", unknown, unknown, clear, light,
                                        reliable_association=True, risky=True)[0], "uncertain")

    def test_light_gate_does_not_override_readable_current_vehicle(self):
        yes = response()
        light = temporal(evidence="Bright headlight and dark body outline")
        self.assertEqual(decide_temporal("car", yes, yes, light, light,
                                        reliable_association=True, risky=True)[:2], ("keep", "car"))

    def test_negated_or_blurred_component_is_not_positive_structure(self):
        for evidence in ("No windshield visible", "windshield not visible", "blurry windshield outline",
                         "indistinct cargo box", "body_type sedan, dark body outline"):
            self.assertFalse(vehicle_structure_evidence({"evidence": evidence}))
        self.assertTrue(vehicle_structure_evidence({"evidence": "No windshield visible, but grille and cabin visible"}))
        self.assertTrue(vehicle_structure_evidence({"evidence": "Cab connected to large enclosed cargo box"}))

    def test_stationary_portal_cannot_borrow_passing_car(self):
        no = response("no", "unknown", body_type="tunnel entrance",
                      evidence="Dark tunnel interior with visible arch structure")
        yes = temporal()
        result = decide_temporal("train", no, no, yes, yes, reliable_association=True,
                                 risky=True, stationary_association=True)
        self.assertEqual(result[0], "delete")

    def test_stationary_parked_car_is_not_deleted(self):
        yes = response()
        result = decide_temporal("car", yes, yes, temporal(), temporal(), reliable_association=True,
                                 risky=True, stationary_association=True)
        self.assertEqual(result[:2], ("keep", "car"))

    def test_stationary_dark_unknown_is_not_background(self):
        unknown = response("uncertain", "unknown", readability="unreadable", evidence="Too dark to distinguish structure")
        result = decide_temporal("car", unknown, unknown, None, None, reliable_association=True,
                                 risky=True, stationary_association=True)
        self.assertEqual(result[0], "uncertain")

    def test_stationary_ambiguous_candidate_cannot_borrow_temporal_vehicle(self):
        no = response("no", "unknown", body_type="tunnel wall", evidence="Visible arch and tunnel wall")
        yes = response(category="truck", body_type="vehicle silhouette")
        temporal_yes = temporal(category="truck", evidence="White cab and front grille visible")
        result = decide_temporal("train", no, yes, temporal_yes, temporal_yes, reliable_association=True,
                                 risky=True, stationary_association=True)
        self.assertEqual(result[0], "uncertain")
        unknown = response("uncertain", "unknown", readability="unreadable")
        result = decide_temporal("car", unknown, unknown, temporal_yes, temporal_yes, reliable_association=True,
                                 risky=True, stationary_association=True)
        self.assertEqual(result[0], "uncertain")

    def test_wide_clear_background_bypasses_unnecessary_tracking(self):
        no = response("no", "unknown", readability="clear", body_type="road surface",
                      evidence="Curved asphalt road with white lane lines and green guardrail")
        result = decide_temporal("bus", no, no, None, None, reliable_association=False,
                                 risky=True, wide_background=True)
        self.assertEqual(result[0], "delete")
        limited = {**no, "readability": "limited"}
        self.assertEqual(decide_temporal("bus", limited, limited, None, None, reliable_association=False,
                                        risky=True, wide_background=True)[0], "uncertain")
        for first, second in ((limited, no), (no, limited)):
            self.assertEqual(decide_temporal("bus", first, second, None, None, reliable_association=False,
                                            risky=True, wide_background=True)[0], "delete")
        vague = {**limited, "evidence": "dark blurry background"}
        self.assertEqual(decide_temporal("bus", vague, no, None, None, reliable_association=False,
                                        risky=True, wide_background=True)[0], "uncertain")

    def test_wide_geometry_alone_does_not_delete(self):
        yes = response()
        self.assertEqual(decide_temporal("car", yes, yes, None, None, reliable_association=False,
                                        risky=True, wide_background=True)[:2], ("keep", "car"))

    def test_only_headlight_confirmation_is_geometry_pending(self):
        unknown = response("uncertain", "unknown", readability="unreadable")
        partial = temporal(candidate_coverage="part_of_object", evidence="Visible headlight belongs to matching car")
        self.assertEqual(decide_temporal("person", unknown, unknown, partial, partial,
                                        reliable_association=True, risky=True)[0], "uncertain")
        missing = {**partial, "candidate_coverage": "uncertain"}
        self.assertEqual(decide_temporal("person", unknown, unknown, missing, missing,
                                        reliable_association=True, risky=True)[0], "uncertain")

    def test_dark_negative_never_structural(self):
        for evidence in ("Dark blurry region with no clear vehicle structure", "No visible vehicle wheels",
                         "Cannot identify details against road", "Darkness inside tunnel", "无法看清车辆"):
            no = response("no", "unknown", evidence=evidence)
            self.assertEqual(decide_verified("truck", no, no)[0], "uncertain")

    def test_named_background_still_deletable(self):
        no = response("no", "unknown")
        self.assertEqual(decide_verified("truck", no, no)[0], "delete")

    def test_risky_delete_requires_reliable_temporal_evidence(self):
        no = response("no", "unknown")
        for reliable in (False, True):
            result = decide_temporal("car", no, no, None, None, reliable_association=reliable, risky=True)
            self.assertEqual(result[0], "uncertain")

    def test_clear_future_target_recovers_current_negative(self):
        no = response("no", "unknown")
        yes = temporal(category="truck", body_type="box_truck", evidence="Cabin connected to large enclosed cargo box")
        result = decide_temporal("car", no, no, yes, yes, reliable_association=True, risky=True)
        self.assertEqual(result[:2], ("change", "truck"))

    def test_wrong_identity_never_recovers(self):
        no = response("no", "unknown")
        yes = temporal()
        for same in (False, "uncertain", None):
            bad = {**yes, "same_target": same}
            result = decide_temporal("car", no, no, bad, bad, reliable_association=True, risky=True)
            self.assertEqual(result[0], "uncertain")
        result = decide_temporal("car", no, no, yes, yes, reliable_association=False, risky=True)
        self.assertEqual(result[0], "uncertain")

    def test_temporal_negative_requires_current_negative(self):
        no = response("no", "unknown")
        tno = temporal("no", "unknown")
        self.assertEqual(decide_temporal("car", no, no, tno, tno, reliable_association=True, risky=True)[0], "delete")
        yes = response()
        self.assertEqual(decide_temporal("car", yes, yes, tno, tno, reliable_association=True, risky=True)[0], "uncertain")

    def test_temporal_conflicting_classes_remain_uncertain(self):
        no = response("no", "unknown")
        self.assertEqual(decide_temporal("car", no, no, temporal(), temporal(category="truck"),
                                        reliable_association=True, risky=True)[0], "uncertain")

    def test_current_readable_target_survives_failed_tracking(self):
        yes = response()
        self.assertEqual(decide_temporal("truck", yes, yes, None, None,
                                        reliable_association=False, risky=True)[:2], ("change", "car"))

    def test_views_enlarged_without_changing_original_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (160, 100), (30, 30, 30)).save(path)
            item = dict(image_path=str(path), box_xyxy=[30, 20, 56, 39])
            views = SemanticReviewer._views(item, verification=True, minimum_side=224, contextual_primary=True)
            self.assertEqual(views["native_crop_size"], (26, 19))
            self.assertEqual(views["crop_xyxy"], (30, 20, 56, 39))
            self.assertGreaterEqual(min(views["primary"][0].size), 224)
            self.assertTrue(views["risk"]["dark"])
            self.assertTrue(views["risk"]["small"])
            for image in views["refined"]:
                image.close()

    def test_end_to_end_mocked_temporal_schema_and_no_detector_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            neighbor = Path(tmp) / "neighbor.png"
            Image.new("RGB", (100, 80), (20, 20, 20)).save(image)
            Image.new("RGB", (50, 40), (140, 140, 140)).save(neighbor)
            metadata = dict(status="available", reliable=True, risk={"small": True, "dark": True},
                views=[dict(image_path=str(neighbor), frame_index=200, offset_seconds=2.4, quality_score=.9)])
            item = dict(id="a", image_path=str(image), box_xyxy=[20, 20, 46, 39],
                        class_id=2, class_name="car", temporal_evidence=metadata)
            reviewer = SemanticReviewer(dict(model_path=tmp, mode="verify_classify", temporal={"enabled": True}), DEFAULT_CLASSES)
            calls = []
            def predict(requests, variant, size):
                calls.append(variant)
                self.assertNotIn("class_id", requests[0])
                self.assertNotIn("class_name", requests[0])
                if variant.startswith("temporal_"):
                    self.assertLessEqual(len(requests[0][variant]), 4)
                    return [temporal(category="truck")]
                return [response("no", "unknown")]
            with patch.object(reviewer, "_ensure_model"), patch.object(reviewer, "_predict", side_effect=predict):
                row = reviewer.review([item])[0]
            self.assertEqual(calls, ["primary", "refined", "temporal_primary", "temporal_refined"])
            self.assertEqual(row["decision"], "change")
            self.assertEqual(row["proposed_class_id"], 7)
            self.assertTrue(row["temporal_used"])
            self.assertEqual(row["temporal_evidence"], metadata)
            self.assertTrue(row["temporal_inference"]["primary"]["same_target"])
            self.assertFalse(row["original_class_supplied"])

    def test_green_neighbor_marker_is_candidate_not_padded_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "frame.png"
            neighbor = Path(tmp) / "neighbor.png"
            Image.new("RGB", (200, 200), (140, 140, 140)).save(image)
            Image.new("RGB", (28, 28), (140, 140, 140)).save(neighbor)
            reviewer = SemanticReviewer(dict(model_path=tmp, mode="verify_classify", temporal={"enabled": True}), DEFAULT_CLASSES)
            views = reviewer._views(dict(image_path=str(image), box_xyxy=[100,100,120,120]),
                                    verification=True, minimum_side=224, contextual_primary=True)
            evidence = dict(reliable=True, views=[dict(image_path=str(neighbor), box_xyxy=[100,100,120,120],
                crop_xyxy=[96,96,124,124], frame_index=10, offset_seconds=.4, quality_score=1)])
            prepared = reviewer._temporal_views(evidence, views)
            marked = prepared["temporal_primary"][1]
            self.assertEqual(marked.getpixel((0,0)), (140,140,140))
            self.assertEqual(marked.getpixel((32,32)), (0,255,80))
            self.assertEqual(marked.getpixel((100,100)), (140,140,140))
            for name in ("temporal_primary", "temporal_refined"):
                for view in prepared[name]:
                    view.close()
            for view in views["refined"]:
                view.close()


if __name__ == "__main__":
    unittest.main()
