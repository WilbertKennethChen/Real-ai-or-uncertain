"""Smoke checks for the committed offline bundle. No private input files required."""

import json
from pathlib import Path
import unittest

from scripts.export_demo import build, challenge, demo_photos, evidence
from src.cost_analysis import scenarios, weighted_cost


ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = (ROOT / "demo/study.js").read_text(encoding="utf8")
        cls.data = json.loads(script.split("const study = ")[1].strip().removesuffix(";"))

    def test_replay_matches_pinned_scores_and_decisions(self):
        points = self.data["points"]
        self.assertEqual([p["budget"] for p in points], [0, 5, 10, 20, 30, 50])
        for point in points:
            self.assertEqual(point["demo"], challenge({"t_pass": point["pass"], "t_flag": point["flag"]}))
        self.assertEqual([photo["decision"] for photo in points[3]["demo"]], ["flag", "review"])
        self.assertEqual([photo["decision"] for photo in points[-1]["demo"]], ["review", "review"])

    def test_public_data_is_aggregate_validation_only(self):
        self.assertEqual(self.data["total"], 116)
        self.assertEqual(sum(c["tie"] for c in self.data["pairs"].values()), 36)
        for key in ("image_id", "group_id", "local_logits", "manifest_version"):
            self.assertNotIn(key, json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "validation"):
            build({"splits": {"test": {}}}, [])

    def test_answer_denominators(self):
        for point in self.data["points"]:
            for method in ("confidence", "random"):
                row = point[method]
                self.assertAlmostEqual(row["errors"], row["false_ai_accusations"] + row["ai_passed"])
                self.assertAlmostEqual(row["selective_error"], row["errors"] / (116 - point["reviews"]))

    def test_crop_replay(self):
        self.assertEqual(self.data["evidence"], [evidence(photo) for photo in demo_photos()])
        for source, photo in zip(self.data["evidence"], self.data["points"][3]["demo"], strict=True):
            self.assertEqual(source["global"], photo["score"])
            self.assertEqual(len(source["patches"]), 9)
            scores = [crop["score"] for crop in source["patches"]]
            self.assertEqual(scores.index(max(scores)), 2)
            self.assertGreater(source["global"], max(scores))
        with self.assertRaisesRegex(ValueError, "crop"):
            evidence({**demo_photos()[0], "local_boxes": [[0, 0, 2, 1]] * 9})

    def test_four_published_methods(self):
        methods = {"patches": self.data, **self.data["variants"]}
        expected = {"whole": (36, 11, 47.429, 0), "patches": (46, 0, 46.585, 36),
                    "grid": (45, 1, 46.566, 35), "mixture": (38, 8, 45.809, 29)}
        self.assertEqual(set(methods), set(expected))
        for key, method in methods.items():
            self.assertEqual([p["budget"] for p in method["points"]], [0, 5, 10, 20, 30, 50])
            for point in method["points"]:
                self.assertEqual("demo" in point, key == "patches")
                for mode in ("confidence", "random"):
                    row = point[mode]
                    self.assertAlmostEqual(row["errors"], row["false_ai_accusations"] + row["ai_passed"])
                    self.assertAlmostEqual(row["selective_error"], row["errors"] / (116 - point["reviews"]))
            primary = method["points"][3]
            self.assertEqual(primary["reviews"], 23)
            self.assertLessEqual(primary["range"][0], primary["confidence"]["selective_error"])
            self.assertLessEqual(primary["confidence"]["selective_error"], primary["range"][1])
            actual = primary["confidence"]
            self.assertEqual((actual["false_ai_accusations"], actual["ai_passed"], primary["random"]["errors"],
                              sum(pair.get("tie", 0) for pair in method["pairs"].values())), expected[key])

    def test_costs_and_break_even_points(self):
        self.assertEqual(len(list(scenarios(self.data))), 288)
        def costs(fp, fn, review):
            return [r["cost"] for r in scenarios(self.data, {"custom": (fp, fn, review)})
                    if r["target_pct"] == 20 and r["policy"] == "confidence"]
        self.assertEqual(costs(1, 1, 0), [47, 46, 46, 46])
        self.assertEqual(costs(5, 1, 0), [191, 230, 226, 198])
        self.assertEqual(costs(1, 5, 0), [91, 46, 50, 78])
        self.assertEqual(costs(1.5, 1, 0), [65, 69, 68.5, 65])
        self.assertEqual(costs(1.25, 1, 0), [56, 57.5, 57.25, 55.5])
        self.assertEqual(costs(0, 0, 0.5), [11.5] * 4)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                weighted_cost(1, 1, 1, [1, 1, bad])

    def test_bill_actual_workload(self):
        rows = list(scenarios(self.data, {"only_review": (0, 0, 1)}))
        self.assertTrue(all(r["cost"] == 0 for r in rows if r["policy"] == "forced"))
        for policy in ("random", "confidence"):
            self.assertEqual([r["cost"] for r in rows if r["policy"] == policy and r["target_pct"] == 50],
                             [58, 57, 58, 58])
