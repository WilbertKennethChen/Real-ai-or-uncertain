import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.dataset import (
    REQUIRED_COLUMNS,
    ViewDataset,
    read_manifest,
    build_eval_samples,
)


class TestMember2Dataset(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"

        self.rows = []

        examples = [
            ("real_train", "genuine_photo", 0, "train"),
            ("ai_train", "generated_photo", 1, "train"),
            ("edited_train", "edited_photo", 1, "train"),
            ("real_val", "genuine_scan", 0, "val"),
            ("ai_val", "edited_document", 1, "val"),
        ]

        for iid, subtype, label, split in examples:
            path = self.root / f"{iid}.png"

            Image.new(
                "RGB", (400, 300), (120, 150, 180)
            ).save(path)

            row = {
                key: "" for key in REQUIRED_COLUMNS
            }

            row.update({
                "image_id": iid,
                "relative_path": path.name,
                "width": 400,
                "height": 300,
                "label": label,
                "subtype": subtype,
                "source": "synthetic_test",
                "source_revision": "v1",
                "group_id": f"group_{iid}",
                "split": split,
                "audit_status": "accepted",
                "provenance": "synthetic_fixture",
            })

            self.rows.append(row)

        rejected = self.rows[0].copy()

        rejected.update({
            "image_id": "pending_image",
            "relative_path": "missing.png",
            "audit_status": "needs_review"
        })

        self.rows.append(rejected)
        self.write_manifest()

    def write_manifest(self):
        with self.manifest.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=sorted(REQUIRED_COLUMNS)
            )
            writer.writeheader()
            writer.writerows(self.rows)

    def tearDown(self):
        self.temp.cleanup()

    def test_accepted_filter(self):
        rows = read_manifest(self.manifest)

        self.assertEqual(len(rows), 5)

    def test_global_views(self):
        ds = ViewDataset(
            self.manifest,
            root=self.root,
            include_local=False
        )

        self.assertEqual(len(ds), 3)

        x, y = ds[0]

        self.assertEqual(tuple(x.shape), (3, 224, 224))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(y.dtype, torch.float32)

    def test_local_views(self):
        ds = ViewDataset(
            self.manifest,
            root=self.root,
            include_local=True
        )

        self.assertGreater(len(ds), 3)

        edited_records = [
            r for r in ds.records
            if ds.rows[r["row_index"]]["subtype"]
            == "edited_photo"
        ]

        self.assertEqual(len(edited_records), 1)

        self.assertEqual(
            edited_records[0]["view_type"], "global"
        )

    def test_dataloader(self):
        ds = ViewDataset(
            self.manifest, root=self.root
        )

        x, y = next(iter(
            DataLoader(ds, batch_size=2)
        ))

        self.assertEqual(
            tuple(x.shape), (2, 3, 224, 224)
        )

        self.assertEqual(tuple(y.shape), (2,))

    def test_validation_samples(self):
        samples = build_eval_samples(
            self.manifest,
            root=self.root,
            split="val"
        )

        self.assertEqual(len(samples), 2)

        for sample in samples:
            self.assertEqual(sample.split, "val")
            self.assertEqual(
                tuple(sample.global_view.shape),
                (3, 224, 224)
            )
            self.assertLessEqual(
                len(sample.local_views), 9
            )

    def test_group_leakage(self):
        self.rows[3]["group_id"] = (
            self.rows[0]["group_id"]
        )

        self.write_manifest()

        with self.assertRaises(ValueError):
            read_manifest(self.manifest)


if __name__ == "__main__":
    unittest.main()
