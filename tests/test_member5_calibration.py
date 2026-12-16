import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.check_member5_export import compare, verified_bytes
from scripts.reproduce_member5 import patch_tables
from src.calibrate import (
    Calibration, UnsupportedFit, assess, brier, fit_platt, fit_validation, group_folds,
    load_scores, model_hash, reliability_bins, score_image, scored_rows, sigmoid,
)


SHA = "a" * 64


def row(i, y, x, **extra):
    return {
        "run_id": "run", "model_version": SHA, "manifest_version": "v1",
        "split": "val", "image_id": f"{i}-{y}", "group_id": str(i), "label": y,
        "subtype": "edited_photo" if y else "genuine_photo",
        "global_logit": x, "local_logits": [], **extra,
    }


class ImageScoring(unittest.TestCase):
    def test_hand_checked_maximum(self):
        for local, expected in (([], -1), ([-2, 2], 2), ([-3, -2], -1), ([-1] * 9, -1)):
            with self.subTest(local=local):
                result = score_image(-1, local)
                self.assertEqual(result["image_logit"], expected)
                self.assertEqual(result["patch_count"], len(local))
                self.assertEqual(result["calibration_status"], "uncalibrated")
                self.assertEqual(result["aggregation_rule"], "max")
                self.assertAlmostEqual(result["manipulation_score"], 1 / (1 + math.exp(-expected)))
                self.assertEqual(result["score_calibrated"], result["manipulation_score"])

    def test_calibration_after_aggregation(self):
        fit = Calibration(0.5, -1, "calibrated")
        score = score_image(-1, [-2, 2], fit)
        self.assertEqual(score["score_calibrated"], 0.5)
        self.assertAlmostEqual(score["manipulation_score"], 0.88079707798)
        self.assertEqual(score["score_calibrated"], score_image(2, [], fit)["score_calibrated"])
        self.assertEqual([sigmoid(v) for v in (-1000, 0, 1000)], [0, 0.5, 1])

    def test_invalid_logits_and_status(self):
        for x, patches in ((math.inf, []), (False, []), (1, [math.nan]), (0, [0] * 10)):
            with self.assertRaises(ValueError):
                score_image(x, patches)
        for a, b, status in [(0, 1, "calibrated"), (-1, 0, "calibrated"), (1, math.inf, "calibrated"),
                             (2, 0, "uncalibrated"), (1, 0, "other")]:
            with self.assertRaises(ValueError):
                Calibration(a, b, status)

    def test_brier_and_reliability_endpoints(self):
        self.assertEqual(brier([0.25, 0.75], [0, 1]), 0.0625)
        bins = reliability_bins([0, 0.1, 0.5, 0.95, 1], [0, 1, 1, 0, 1])
        self.assertEqual([b["count"] for b in bins], [1, 1, 0, 0, 0, 1, 0, 0, 0, 2])
        self.assertIsNone(bins[2]["observed_fraction"])
        self.assertEqual(bins[-1]["observed_fraction"], 0.5)
        self.assertAlmostEqual(bins[-1]["mean_score"], 0.975)


class GroupedFit(unittest.TestCase):
    def test_known_maximum_likelihood_solution(self):
        # At x=0 and x=2 the empirical rates are 1/4 and 3/4.
        fit = fit_platt([0] * 4 + [2] * 4, [0, 0, 0, 1, 0, 1, 1, 1])
        self.assertAlmostEqual(fit.calibrator_a, math.log(3))
        self.assertAlmostEqual(fit.calibrator_b, -math.log(3))

    def test_unsupported_fit(self):
        for x, y in [([0, 1], [1, 1]), ([2, 2], [0, 1]), ([1, -1], [0, 1]),
                     ([0, 1], [0, 1]), ([0, 1, 1, 2], [0, 0, 1, 1])]:
            with self.assertRaises(UnsupportedFit):
                fit_platt(x, y)

    def test_unsupported_candidate_keeps_identity(self):
        rows = [row(i, y, i) for i in range(10) for y in (0, 1)]
        report, _ = assess(rows, [r["global_logit"] for r in rows])
        self.assertEqual(report["selected"]["calibration_status"], "uncalibrated")
        self.assertNotIn("platt_oof", report["brier"])

    def test_validation_only(self):
        for split in ("train", "test", "external"):
            with self.assertRaises(ValueError):
                assess([row(0, 0, 2), row(1, 1, 0, split=split)], [2, 0])

    def test_folds_are_disjoint_and_order_independent(self):
        rows = [row(i, y, 1) for i in range(13) for y in (0, 1)]
        self.assertEqual(group_folds(rows), group_folds(list(reversed(rows))))
        report, predictions = assess(rows, [1] * len(rows))
        self.assertEqual(len(report["folds"]), 5)
        self.assertEqual(sum(d["held_images"] for d in report["folds"]), len(rows))
        for group in range(13):
            self.assertEqual(len({p["fold"] for p in predictions if p["group_id"] == str(group)}), 1)

    def test_favorable_fit_is_selected_without_fitting_held_groups(self):
        # Every group has the same finite optimum. The raw logits are overconfident.
        rows = [row(i, y, v, image_id=f"{i}-{j}") for i in range(10)
                for j, (v, y) in enumerate(zip([-8] * 4 + [8] * 4, [0, 0, 0, 1, 0, 1, 1, 1]))]
        x = [r["global_logit"] for r in rows]
        report, pred = assess(rows, x)
        self.assertEqual(report["selected"]["calibration_status"], "calibrated")
        self.assertAlmostEqual(report["brier"]["platt_oof"], 0.1875)
        fold = pred[0]["fold"]
        for i, p in enumerate(pred):
            if p["fold"] == fold:
                x[i] *= 2
        changed, _ = assess(rows, x)
        self.assertEqual(report["folds"][fold], changed["folds"][fold])

    def test_patch_sensitivity_averages_exact_subsets(self):
        rows = [row(1, 0, -1, subtype=s, local_logits=[1] + [-2] * 8)
                for s in ("genuine_photo", "genuine_scan")]
        pred = [dict(image_id=r["image_id"], raw=sigmoid(1), platt_oof=0.5) for r in rows]
        _, sensitivity = patch_tables(rows, pred, 0.55)
        for point in sensitivity:
            self.assertAlmostEqual(point["expected_binary_rate"], point["patches"] / 9)


class Exchange(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "raw.jsonl"

    def load(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return load_scores(self.path, "val")

    def test_bad_input_rejected(self):
        original = row(0, 0, -1)
        for updates in ({"run_id": "other"}, {"manifest_version": "new"}, {"model_version": "new"},
                        {"image_id": "0-0"}, {"subtype": "genuine_scan"}, {"label": True},
                        {"split": "external"}, {"score_calibrated": 0.4}, {"decision": "pass"},
                        {"patch_count": 2}, {"image_logit": 3}, {"local_boxes_original": [[0] * 4]}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.load([original, {**row(0, 1, 0), **updates}])
        with self.assertRaises(ValueError):
            self.load([])

    def test_model_hash_and_apply(self):
        rows = self.load([row(0, 0, 1, model_version="symbolic")])
        with self.assertRaises(ValueError):
            model_hash(rows)
        model = self.path.parent / "model.onnx"
        model.write_bytes(b"one")
        digest = model_hash(rows, model)
        self.assertEqual(digest, hashlib.sha256(b"one").hexdigest())
        out = self.path.parent / "fit"
        fit_validation(rows, digest, out)
        meta = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
        holdout = [row(1, 1, 1, model_version="symbolic", split="external", manifest_version="v2")]
        result, = scored_rows(holdout, meta, digest)
        self.assertEqual(result["validation_manifest_version"], "v1")
        self.assertEqual(result["manifest_version"], "v2")
        self.assertEqual(result["score_calibrated"], sigmoid(1))
        model.write_bytes(b"two")
        with self.assertRaises(ValueError):
            list(scored_rows(holdout, meta, model_hash(holdout, model)))
        with self.assertRaises(ValueError):
            model_hash([row(1, 0, 1)], model)

    def test_export_alignment_and_drift(self):
        rows = [row(1, 0, -1, local_logits=[1], local_boxes_original=[[0, 0, 1, 1]])]
        result = compare(rows, [{**rows[0], "local_logits": [-1]}])
        self.assertEqual(result["binary_changes"], 1)
        self.assertEqual(result["max_view_logit_gap"], 2)
        for field in ("image_id", "local_boxes_original", "group_id", "label"):
            with self.assertRaises(ValueError):
                compare(rows, [{**rows[0], field: None}])

    def test_held_out_image_is_blocked_before_archive_read(self):
        with self.assertRaisesRegex(ValueError, "non-development"):
            verified_bytes(None, {"proposed_split": "test"})


if __name__ == "__main__":
    unittest.main()
