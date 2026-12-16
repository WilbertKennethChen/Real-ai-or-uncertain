"""Offline tests for the optional V3 benchmark. All holdout scores here are synthetic."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import random
import tempfile
import unittest

from src.benchmark import WEIGHTS, build, export, public_payload
from src.cost_analysis import scenarios
from src.decision_policy import Thresholds
from src.evaluate import Sample, apply_policy, load_samples, policy_metrics
from src.policy_optimizer import Infeasible, fit
from src.statistical_analysis import bootstrap, diagnostics, grouped_folds, ranking

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/member6_scores.jsonl"
OPTIONS = dict(draws=30, seed=42, budget=.20, min_recall=.5, max_fpr=1., weights=WEIGHTS)


def samples(scores):
    return [Sample(dict(group_id=str(i//2), image_id=str(i), split="val", label=i%2),
                   v, "uncalibrated", None, False) for i, v in enumerate(scores)]


class OptimizerTest(unittest.TestCase):
    def test_brute_force_with_ties_and_endpoints(self):
        rng = random.Random(13)
        for _ in range(60):
            rows = samples(rng.choices([0, .25, .5, .75, 1], k=10))
            budget = rng.choice([0, .2, .5, 1])
            minimum = rng.choice([0, .4, 1])
            maximum = rng.choice([0, .4, 1])

            def objective(cuts):
                m = policy_metrics(rows, apply_policy(rows, cuts))
                if (m["review_rate"] > budget or m["ai_recall"] < minimum
                        or m["false_ai_accusation_rate"] > maximum):
                    return float("inf")
                return m["false_ai_accusations"]*5 + m["ai_passed"] + .25*m["review_count"]

            best = min(objective(Thresholds(i/8, j/8)) for i,j in combinations(range(9), 2))
            args = (rows, [5, 1, .25], budget, minimum, maximum)
            if best == float("inf"):
                with self.assertRaises(Infeasible):
                    fit(*args)
            else:
                chosen = fit(*args)
                self.assertEqual(objective(chosen), best)
                self.assertEqual(fit(rows[::-1], *args[1:]), chosen)

    def test_no_split_ties_and_mandatory_review(self):
        rows = samples([.5]*10)
        rows[0] = replace(rows[0], short_side=127)
        rows[1] = replace(rows[1], known_out_of_scope=True)
        with self.assertRaises(Infeasible):
            fit(rows, [1,1,0], budget=.1)
        decisions = apply_policy(rows, fit(rows, [1,1,0]))
        self.assertEqual([d for d,_ in decisions[:2]], ["review", "review"])
        self.assertEqual(set(d for d,_ in decisions[2:]), {"flag"})
        with self.assertRaises(Infeasible):
            fit(rows, [1,1,0], max_fpr=.5)

    def test_validation_only(self):
        rows = samples([.2,.7])
        rows[0].row["split"] = "test"
        with self.assertRaises(ValueError):
            fit(rows, [1,1,0])


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.rows = load_samples(FIXTURE, ("val", "test", "external"))

    def test_ranking_and_missing_class(self):
        self.assertEqual(ranking(samples([.1,.9,.2,.8]))[:2], (1,1))
        tied = diagnostics(samples([.5]*4))
        self.assertEqual(tied["matrix"]["50"], [0,2,0,2])
        self.assertEqual((tied["auroc"], tied["ap"], tied["brier"], tied["ece"]), (.5,.5,.25,0))
        self.assertEqual(tied["risk"], [[1, .5]])
        one = diagnostics(samples([0]))
        self.assertIsNone(one["auroc"])
        self.assertIsNone(one["recall"])

    def test_pairs_stay_together(self):
        rows = samples([.2,.9]*12)
        n = 0
        for train, held in grouped_folds(rows, 42):
            n += len(held)
            self.assertFalse({r.row["group_id"] for r in held} & {r.row["group_id"] for r in train})
        self.assertEqual(n, len(rows))
        ci = bootstrap(rows, {"paired":[1,-1]*12}, 50, 42)
        self.assertEqual(ci, {"auroc":[1,1], "paired":[0,0]})

    def test_unmatched_inputs_and_holdout_requirements(self):
        rows = self.rows["val"]
        with self.assertRaises(ValueError):
            build({"A":rows, "B":rows[:-1]}, OPTIONS)
        with self.assertRaises(ValueError):
            build({"A":self.rows["test"]}, OPTIONS, "test")
        _, frozen, _ = build({"A":rows}, OPTIONS)
        frozen["methods"]["A"]["confidence"]["t_pass"] = 0
        with self.assertRaisesRegex(ValueError, "changed"):
            build({"A":self.rows["test"]}, OPTIONS, "test", frozen)

    def test_synthetic_holdouts_and_overlap(self):
        _, frozen, _ = build({"newModel":self.rows["val"]}, OPTIONS)
        for split in ("test", "external"):
            data, _, sweep = build({"newModel":self.rows[split]}, OPTIONS, split, frozen)
            self.assertEqual(set(data["methods"]["newModel"]["domains"]["all"]["matrix"]), {"50"})
            self.assertEqual({s["split"] for s in scenarios(sweep)}, {split})
        self.rows["test"][0].row["group_id"] = self.rows["val"][0].row["group_id"]
        with self.assertRaisesRegex(ValueError, "group_id"):
            build({"newModel":self.rows["test"]}, OPTIONS, "test", frozen)

    def test_reusable_reports(self):
        methods = {"futureModel":self.rows["val"]}
        data, frozen, sweep = build(methods, OPTIONS)
        self.assertEqual(len(list(scenarios(sweep))), 72)
        self.assertNotIn("image_id", public_payload(data))
        with self.assertRaises(ValueError):
            public_payload(frozen)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fresh"
            export(path, data, frozen, sweep)
            with self.assertRaises(FileExistsError):
                export(path, data, frozen, sweep)
            self.assertEqual(json.loads((path/"website_data.json").read_text()), data)

    def test_committed_benchmark(self):
        script = (ROOT / "demo/benchmark-data.js").read_text(encoding="utf8")
        data = json.loads(script.removeprefix("const benchmarkData = ").strip().removesuffix(";"))
        self.assertEqual(data["split"], "val")
        self.assertEqual(len(data["methods"]), 4)
        for m in data["methods"].values():
            self.assertEqual(m["groups"], 58)
            self.assertEqual(m["domains"]["all"]["n"], 116)
            self.assertEqual(len(m["experiments"]["equal"]["folds"]), 5)
            self.assertLessEqual(m["intervals"]["auroc"][0], .5)
            self.assertGreaterEqual(m["intervals"]["auroc"][1], .5)
        opt = data["methods"]["patches"]["experiments"]["false_flag"]
        self.assertEqual(opt["optimized"]["cost"], 154.25)
        self.assertEqual(opt["optimized"]["shuffled"], 162.75)
        self.assertEqual(opt["confidence"]["cost"], 231)
