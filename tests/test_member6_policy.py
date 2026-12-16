import json
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.decision_policy import Thresholds, decide
from src.evaluate import (
    apply_policy, budget_thresholds, compare_split, evaluate_holdouts, image_score,
    load_samples, paired_diagnostics, select_thresholds,
)
from src.plot_policy import table_rows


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


class ReviewBudgetTests(unittest.TestCase):
    def setUp(self):
        self.val = load_samples(FIXTURE, ("val",))["val"]

    def test_nearest_budget_ties_and_exact_half(self):
        rows = [replace(s, score=v) for s, v in zip(self.val, [0.5, 0.4, 0.6, 0, 1])]
        for budget, expected in ((0, 0), (0.2, 1), (0.4, 1), (0.6, 3), (1, 3)):
            band = budget_thresholds(rows, budget)
            outcomes = [d for d, _ in apply_policy(rows, band)]
            self.assertEqual(outcomes.count("review"), expected)
            self.assertEqual(outcomes[0], "review" if expected else "flag")
            self.assertEqual(outcomes[1] == "review", outcomes[2] == "review")
            self.assertEqual(outcomes[-2:], ["pass", "flag"])

    def test_separate_holdout_uses_realized_workload_without_refitting(self):
        frozen = select_thresholds(self.val, [0.2, 0, 0.5])
        test = [replace(s, score=0.5) for s in load_samples(FIXTURE, ("test",))["test"]]
        report, _ = evaluate_holdouts({"test": test}, frozen, repeats=5)
        self.assertEqual(report["group_overlap_checked_splits"], ["val", "test"])
        result = report["splits"]["test"]
        self.assertEqual(frozen["validation_metrics"]["review_count"], 1)
        self.assertEqual(result["random_review"]["review_count"], len(test))
        self.assertIsNone(result["random_review"]["selective_error"]["mean"])
        self.assertIsNone(result["with_abstention"]["selective_error"])
        self.assertEqual(result["with_abstention"]["ai_recall"], 0)
        self.assertEqual(result["additional_points"][0]["with_abstention"]["review_count"], 1)
        frozen["additional_points"][0]["t_pass"] = 0.1
        with self.assertRaisesRegex(ValueError, "changed after selection"):
            evaluate_holdouts({"test": test}, frozen)

    def test_random_draws_against_explicit_review_sets(self):
        rows = [replace(s, score=v) for s, v in zip(self.val, [0.99, 0.53, 0.2, 0.9, 0.7])]
        rows[0] = replace(rows[0], short_side=120)
        rows[-1] = replace(rows[-1], known_out_of_scope=True)
        policy = select_thresholds(rows, [0.6])
        result, decisions = compare_split(rows, policy, 100, 9)
        self.assertEqual(result, compare_split(rows[::-1], policy, 100, 9)[0])
        self.assertTrue(all(d["decision"] in ("review", d["forced_choice"]) for d in decisions))
        actual = result["with_abstention"]
        self.assertEqual((actual["review_count"], actual["ai_passed"], actual["ai_flagged"]), (3, 1, 1))
        self.assertEqual(actual["review_effectiveness"], 1)
        self.assertEqual(actual["selective_error"], 0.5)
        control = result["random_review"]
        self.assertEqual((control["mandatory_count"], control["discretionary_count"]), (2, 1))
        rng = random.Random(9)
        errors = []
        for _ in range(100):
            reviewed = {0, 4, *rng.sample([1, 2, 3], 1)}
            errors.append(sum((s.score >= 0.5) != s.row["label"] for i, s in enumerate(rows)
                              if i not in reviewed))
        self.assertEqual(control["errors"]["mean"], sum(errors) / 100)
        self.assertEqual(control["selective_error"]["mean"], sum(errors) / 200)
        self.assertEqual(control["errors"]["p025"], sorted(errors)[2])
        self.assertEqual(control["errors"]["p975"], sorted(errors)[97])

    def test_no_genuine_denominator_and_no_discretionary_reviews(self):
        policy = select_thresholds(self.val, [0])
        external = [s for s in load_samples(FIXTURE, ("external",))["external"] if s.row["label"]]
        report, _ = evaluate_holdouts({"external": external}, policy, repeats=10)
        result = report["splits"]["external"]
        self.assertIsNone(result["with_abstention"]["false_ai_accusation_rate"])
        self.assertIsNone(result["random_review"]["false_ai_accusation_rate"]["mean"])
        self.assertIsNone(result["random_review"]["review_effectiveness"]["mean"])

    def test_rejects_wrong_split_budget_and_scoring_configuration(self):
        test = load_samples(FIXTURE, ("test",))
        with self.assertRaisesRegex(ValueError, "val rows only"):
            select_thresholds(test["test"], [0.2])
        for budgets in ([-0.1], [1.01], [float("nan")], [0, 0]):
            with self.assertRaises(ValueError):
                select_thresholds(self.val, budgets)
        policy = select_thresholds(self.val, [0.2])
        for field in ("model_version", "calibrator_a", "aggregation_rule"):
            altered = [replace(s, row={**s.row, field: "changed"}) for s in test["test"]]
            with self.assertRaisesRegex(ValueError, field):
                evaluate_holdouts({"test": altered}, policy)
        with self.assertRaisesRegex(ValueError, "calibration_status"):
            evaluate_holdouts({"test": [replace(s, calibration_status="calibrated") for s in test["test"]]}, policy)

    def test_paired_statistics_exclude_unmatched_and_generated(self):
        self.val[3].row["group_id"] = self.val[0].row["group_id"]
        self.val[2].row["group_id"] = self.val[1].row["group_id"]
        self.val[3] = replace(self.val[3], score=self.val[0].score)
        self.assertEqual(paired_diagnostics(self.val), {
            "pairs": 1, "equal": 1, "same_verdict": 1, "edited_higher": 0, "genuine_higher": 0,
        })

    def test_cli_sweep_table_and_single_split(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            policy, report, decisions = folder / "policy.json", folder / "report.json", folder / "decisions.jsonl"
            args = [FIXTURE, "--policy", policy, "--report", report, "--random-repeats", 20, "--seed", 7]
            result = invoke("select", *args, "--review-budget", 0.2, 0, 0.5, "--decisions", decisions)
            self.assertEqual(result.returncode, 0, result.stderr)
            val = json.loads(report.read_bytes())
            self.assertTrue(val["exploratory"])
            self.assertEqual(set(val["splits"]), {"val"})
            self.assertEqual(len(decisions.read_text().splitlines()), len(self.val))
            table = list(table_rows(val["splits"]["val"]))
            self.assertEqual(len(table), 7)
            self.assertEqual(sum(r["primary"] for r in table), 2)
            for confidence, control in zip(table[1::2], table[2::2]):
                self.assertEqual(confidence["review_count"], control["review_count"])
                self.assertEqual(confidence["answered"], control["answered"])
            result = invoke("evaluate", *args, "--split", "external")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(set(json.loads(report.read_bytes())["splits"]), {"external"})


if __name__ == "__main__":
    unittest.main()
