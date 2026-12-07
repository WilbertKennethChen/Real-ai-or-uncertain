import unittest
from collections import Counter

from src.sampler import SampledViewDataset


class MockDataset:

    def __init__(self):
        self.rows = []
        self.records = []

        for label, subtype in [
            (0, "genuine_photo"),
            (1, "generated_photo")
        ]:
            for source, count in [
                ("source_A", 90),
                ("source_B", 10)
            ]:
                for i in range(count):
                    iid = f"{label}_{source}_{i}"
                    row_index = len(self.rows)

                    self.rows.append({
                        "image_id": iid,
                        "group_id": iid,
                        "source": source,
                        "subtype": subtype,
                    })

                    for view_type in [
                        "global", "local"
                    ]:
                        self.records.append({
                            "row_index": row_index,
                            "label": label,
                            "view_type": view_type
                        })

    def __getitem__(self, index):
        return self.records[index]


class TestMember2Sampler(unittest.TestCase):

    def setUp(self):
        self.dataset = MockDataset()

        self.reference = SampledViewDataset(
            self.dataset,
            num_samples=10000,
            mode="reference",
            seed=42
        )

        self.balanced = SampledViewDataset(
            self.dataset,
            num_samples=10000,
            mode="source_balanced",
            seed=42
        )

    def test_equal_budget(self):
        self.assertEqual(len(self.reference), 10000)
        self.assertEqual(len(self.balanced), 10000)

    def test_label_balance(self):
        for sampler in [self.reference, self.balanced]:
            counts = Counter(
                x["label"] for x in sampler.exposure
            )

            self.assertEqual(counts[0], 5000)
            self.assertEqual(counts[1], 5000)

    def test_reference_distribution(self):
        counts = Counter(
            x["source"] for x in self.reference.exposure
        )

        ratio = counts["source_A"] / 10000

        print(f"\nReference source A: {ratio:.2%}")

        self.assertAlmostEqual(
            ratio, 0.9, delta=0.03
        )

    def test_source_balance(self):
        counts = Counter(
            x["source"] for x in self.balanced.exposure
        )

        ratio = counts["source_A"] / 10000

        print(f"\nBalanced source A: {ratio:.2%}")

        self.assertAlmostEqual(
            ratio, 0.5, delta=0.03
        )

    def test_view_balance(self):
        for sampler in [self.reference, self.balanced]:
            counts = Counter(
                x["view_type"] for x in sampler.exposure
            )

            ratio = counts["global"] / 10000

            print(f"\n{sampler.mode} global: {ratio:.2%}")

            self.assertAlmostEqual(
                ratio, 0.5, delta=0.03
            )

    def test_reproducibility(self):
        repeated = SampledViewDataset(
            self.dataset,
            num_samples=10000,
            mode="reference",
            seed=42
        )

        self.assertEqual(
            self.reference.indices,
            repeated.indices
        )

    def test_matched_strata(self):
        reference = [
            (x["label"], x["subtype"])
            for x in self.reference.exposure
        ]

        balanced = [
            (x["label"], x["subtype"])
            for x in self.balanced.exposure
        ]

        self.assertEqual(reference, balanced)


if __name__ == "__main__":
    unittest.main()
