import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from human_depiction.evaluate import MANIFEST_FIELDS, Subject, binary_metrics, decision_metrics, load_manifest
from human_depiction.model import DEFAULT_MODEL
from human_depiction.predict import Classifier, CropPolicy, crop_subject, parse_box, resize_crop
from human_depiction.prepare_data import deduplicate


class CropTests(unittest.TestCase):
    def test_clipped_crop_and_padding(self):
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        box = (-8, 2, 6, 16)
        crop, reason = crop_subject(image, box, CropPolicy())
        self.assertIsNone(reason)
        self.assertEqual(crop.shape, (20, 8, 3))
        resized = resize_crop(crop, CropPolicy(padding_rgb=[128, 128, 128]))
        self.assertEqual(resized.shape, (224, 224, 3))
        np.testing.assert_array_equal(resized[112, 0], [128, 128, 128])
        np.testing.assert_array_equal(resized[112, 112], [255, 255, 255])

    def test_invalid_and_small_boxes(self):
        image = np.zeros((12, 12, 3), dtype=np.uint8)
        self.assertIsNone(parse_box("1234"))
        self.assertIsNone(parse_box((1, 2, float("nan"), 5)))
        policy = CropPolicy(min_target_side=3)
        self.assertEqual(crop_subject(image, (20, 20, 21, 21), policy)[1], "invalid_box")
        self.assertEqual(crop_subject(image, (2, 2, 4, 8), policy)[1], "low_input_quality")

    def test_official_center_discards_outer_edges(self):
        crop = np.zeros((90, 270, 3), dtype=np.uint8)
        crop[:, 90:180] = 245
        output = resize_crop(crop, CropPolicy(resize="official-center"))
        self.assertEqual(output.shape, (224, 224, 3))
        np.testing.assert_allclose(output, 245)


class ReportTests(unittest.TestCase):
    def test_abstention_and_missing_scores_stay_in_denominators(self):
        example = Subject("a", Path("a.jpg"), (0, 0, 9, 9), "physical", "person", "0", "0", "0")
        depicted = Subject("b", Path("b.jpg"), (0, 0, 9, 9), "depicted", "print", "0", "0", "0")
        rows = [(example, 0.99, None), (example, None, "invalid_box"), (depicted, 0.55, "low_confidence")]
        report = decision_metrics(rows, CropPolicy())
        self.assertEqual(report["unsafe_exemption_rate"], 0.5)
        self.assertEqual(report["coverage"], 1 / 3)
        self.assertEqual(report["definitive_recall"]["depicted"], 0)
        self.assertEqual(binary_metrics(rows)["balanced_accuracy"], 0.5)
        self.assertEqual(binary_metrics(rows)["n_without_score"], 1)

    def test_manifest_rejects_group_leakage(self):
        row = dict(subject_id="a", image_id="a", image_path="a.jpg", source="custom", license="permission",
                   x1=0, y1=0, x2=9, y2=9, label="physical", subtype="person", group_id="shared",
                   split="pilot", review_status="verified", occluded=0, truncated=0, mixed_scene=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerow(row)
                writer.writerow(dict(row, subject_id="b", image_id="b", image_path="b.jpg",
                                     label="depicted", subtype="print", split="acceptance"))
            with self.assertRaisesRegex(ValueError, "group_id appears in multiple splits"):
                load_manifest(path, "pilot")

    def test_open_images_duplicate_and_conflict_removal(self):
        from collections import Counter

        a = ("img", "person", 0.0, 0.0, 0.5, 0.5, "physical", "0", "0", "xclick")
        b = ("img", "woman", 0.0, 0.0, 0.5, 0.5, "physical", "0", "0", "xclick")
        c = ("img", "person", 0.5, 0.5, 1.0, 1.0, "depicted", "0", "0", "xclick")
        counts = Counter()
        self.assertEqual(deduplicate([a, b, c], counts), [a, c])
        self.assertEqual(counts["duplicate_rows"], 1)
        conflicting = (*b[:6], "depicted", *b[7:])
        self.assertEqual(deduplicate([a, conflicting, c], counts), [c])
        self.assertEqual(counts["label_conflict_rows"], 2)


@unittest.skipUnless(DEFAULT_MODEL.exists(), "Fetch the official model to run the interpreter smoke test")
class ModelSmokeTest(unittest.TestCase):
    def test_official_file_and_safe_outputs(self):
        classifier = Classifier()
        rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
        box = (-8, 20, 140, 200)
        result = classifier.predict(rgb, box)
        self.assertEqual(result["bbox_xyxy"], list(box))
        self.assertIn(result["label"], {"physical", "depicted", "uncertain"})
        self.assertTrue(0 <= result["p_depicted"] <= 1)
        self.assertEqual(classifier.predict(rgb, box, known_out_of_scope=True)["reason"], "out_of_scope")
        invalid = classifier.predict(rgb, (320, 0, 328, 90))
        self.assertEqual(invalid["label"], "uncertain")
        self.assertIsNone(invalid["p_depicted"])
        self.assertEqual(invalid["reason"], "invalid_box")


if __name__ == "__main__":
    unittest.main()
