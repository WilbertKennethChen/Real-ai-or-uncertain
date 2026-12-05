import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.decision_policy import Thresholds, decide
from src.evaluate import evaluate_holdouts, image_score, load_samples, select_thresholds


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "member6_scores.jsonl"


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "src.evaluate", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True,
    )


class PolicyTests(unittest.TestCase):
    def test_score_bounds_and_overrides(self):
        self.assertEqual(decide(0.20).decision, "pass")
        self.assertEqual(decide(0.90).decision, "flag")
        self.assertEqual(decide(0.50).reason, "in_review_band")
        self.assertEqual(decide(0.90, short_side=128).decision, "flag")
        self.assertEqual(decide(0.90, short_side=127).reason, "low_resolution")
        self.assertEqual(decide(0.20, known_out_of_scope=True).reason, "known_out_of_scope")
        invalid = decide(0.99, known_out_of_scope=True, error="invalid_image")
        self.assertEqual((invalid.decision, invalid.reason, invalid.score), ("error", "invalid_image", None))
        for score in (None, float("nan"), float("inf"), -0.1, 1.1):
            failure = decide(score)
            self.assertEqual((failure.decision, failure.reason, failure.score), ("error", "runtime_error", None))
        with self.assertRaises(ValueError):
            Thresholds(0.5, 0.5)

    def test_calibrated_and_raw_scores(self):
        row = {"global_logit": -1000, "local_logits": [0.0]}
        self.assertEqual(image_score(row), (0.5, "uncalibrated"))
        self.assertEqual(image_score({**row, "local_logits": []}), (0.0, "uncalibrated"))
        self.assertEqual(image_score({**row, "manipulation_score": 0.76}), (0.76, "uncalibrated"))
        self.assertEqual(image_score({
            **row, "score_calibrated": 0.92, "calibration_status": "calibrated",
        }), (0.92, "calibrated"))
        with self.assertRaisesRegex(ValueError, "requires calibration_status"):
            image_score({**row, "score_calibrated": 0.92})

    def test_load_dimensions_from_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.write_text(
                "image_id,width,height\n"
                + "".join(f"val-{i},400,{127 + i - 1}\n" for i in range(1, 6)),
                encoding="utf-8",
            )
            validation = load_samples(FIXTURE, ("val",), manifest)["val"]
            self.assertEqual([row.short_side for row in validation], list(range(127, 132)))

    def test_select_then_evaluate_on_disjoint_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            validation, holdouts = tmp / "val.jsonl", tmp / "holdouts.jsonl"
            policy, report, decisions = tmp / "policy.json", tmp / "report.json", tmp / "decisions.jsonl"
            rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
            # These two incomplete rows would fail shared score validation if the wrong split were read.
            val_rows = [row for row in rows if row["split"] == "val"] + [{"split": "test"}]
            held_out_rows = [row for row in rows if row["split"] != "val"] + [{"split": "val"}]
            for path, samples in ((validation, val_rows), (holdouts, held_out_rows)):
                path.write_text("\n".join(map(json.dumps, samples)) + "\n", encoding="utf-8")

            fit = invoke("select", validation, "--policy", policy)
            self.assertEqual(fit.returncode, 0, fit.stderr)
            frozen = policy.read_bytes()
            settings = json.loads(frozen)
            self.assertEqual((settings["selected_on"], settings["t_pass"], settings["t_flag"]), ("val", 0.05, 0.70))
            self.assertNotEqual(invoke("select", validation, "--policy", policy).returncode, 0)

            result = invoke("evaluate", holdouts, "--policy", policy, "--report", report, "--decisions", decisions)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(policy.read_bytes(), frozen)
            results = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(results["group_overlap_checked_splits"], ["val", "test", "external"])
            self.assertNotIn("validation_group_ids", results["policy"])
            splits = results["splits"]
            for split, false_count, recalled, reviews, baseline_recalled in (
                ("test", 1, 1, 2, 2), ("external", 0, 2, 3, 3),
            ):
                abstention, baseline = splits[split]["with_abstention"], splits[split]["forced_choice"]
                self.assertEqual(abstention["false_ai_accusations"], false_count)
                self.assertEqual(abstention["false_ai_accusation_rate"], false_count / 3)
                self.assertEqual(abstention["ai_recall"], recalled / 3)
                self.assertEqual(abstention["review_count"], reviews)
                self.assertEqual(abstention["review_rate"], reviews / 6)
                self.assertEqual(baseline["false_ai_accusations"], 2)
                self.assertEqual(baseline["ai_recall"], baseline_recalled / 3)
                self.assertEqual(baseline["review_count"], 0)
            self.assertEqual(splits["test"]["with_abstention"]["review_reasons"], {
                "in_review_band": 1, "low_resolution": 1,
            })
            self.assertEqual(splits["external"]["with_abstention"]["review_reasons"], {
                "in_review_band": 2, "known_out_of_scope": 1,
            })
            verdicts = {
                row["image_id"]: row
                for row in map(json.loads, decisions.read_text(encoding="utf-8").splitlines())
            }
            self.assertEqual(len(verdicts), 12)
            self.assertEqual(verdicts["test-3"]["reason"], "low_resolution")
            self.assertEqual(verdicts["external-1"]["reason"], "known_out_of_scope")
            self.assertEqual(verdicts["test-4"]["local_logits"], [-0.9, 3.2])
            self.assertEqual({row["policy_version"] for row in verdicts.values()}, {settings["policy_version"]})

    def test_rejects_groups_shared_across_splits(self):
        policy = select_thresholds(load_samples(FIXTURE, ("val",))["val"])
        for split, group, earlier_split in (
            ("test", "gv1", "val"),
            ("external", "gv2", "val"),
            ("external", "gt1", "test"),
        ):
            with self.subTest(split=split, group=group):
                holdouts = load_samples(FIXTURE, ("test", "external"))
                holdouts[split][0].row["group_id"] = group
                with self.assertRaisesRegex(ValueError, f"group_id '{group}'.*{earlier_split} and {split}"):
                    evaluate_holdouts(holdouts, policy)

    def test_old_policies_still_check_holdout_groups(self):
        policy = select_thresholds(load_samples(FIXTURE, ("val",))["val"])
        del policy["validation_group_ids"]
        holdouts = load_samples(FIXTURE, ("test", "external"))
        holdouts["test"][1].row["group_id"] = holdouts["test"][0].row["group_id"]
        report, _ = evaluate_holdouts(holdouts, policy)
        self.assertEqual(report["group_overlap_checked_splits"], ["test", "external"])
        holdouts["external"][0].row["group_id"] = holdouts["test"][0].row["group_id"]
        with self.assertRaisesRegex(ValueError, "group_id 'gt1'.*test and external"):
            evaluate_holdouts(holdouts, policy)


if __name__ == "__main__":
    unittest.main()
