from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.benchmark_views import _model_weights, fixture_images, load_validation_manifest, run_comparison


class BenchmarkHandoffTests(unittest.TestCase):
    def test_member2_manifest_runs_only_accepted_validation_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "van.png"
            image.write_bytes(fixture_images()[0].source)
            manifest = root / "manifest.csv"
            manifest.write_text(
                "image_id,relative_path,group_id,split,label,subtype,audit_status\n"
                "valid,van.png,pair1,val,1,edited_photo,accepted\n"
                "audit,missing.png,pair2,val,1,edited_photo,needs_review\n"
                "internal,missing.png,pair3,test,0,genuine_photo,accepted\n",
                encoding="utf-8-sig",
            )
            samples = load_validation_manifest(manifest, root)
            rows, summary = run_comparison(samples, lambda views: np.arange(len(views)), warmup=1)

        self.assertEqual(summary["timed_images"], 1)
        self.assertEqual(rows[0]["image_id"], "valid")
        self.assertEqual(rows[0]["split"], "val")
        self.assertEqual(rows[0]["global_only_logit"], 0)
        self.assertEqual(rows[0]["local_logits"], [1, 2, 3])
        self.assertEqual(rows[0]["image_logit"], 3)

    def test_legacy_manifest_still_works(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            manifest.write_text(
                "image_id,image_path,group_id,split,label,subtype\n"
                "legacy,van.png,pair1,validation,1,edited_photo\n",
                encoding="utf-8",
            )
            samples = load_validation_manifest(manifest, root)
        self.assertEqual(samples[0].source, root.resolve() / "van.png")
        self.assertEqual(samples[0].metadata["split"], "validation")

    def test_checkpoint_keys_match_torchvision_model(self):
        weight = object()
        keys = {"classifier.3.weight": weight}
        for checkpoint in (
            {"stage": "head_only", "state_dict": {"backbone.classifier.3.weight": weight}},
            {"model_state_dict": keys},
            keys,
        ):
            with self.subTest(fields=list(checkpoint)):
                self.assertEqual(_model_weights(checkpoint), keys)


if __name__ == "__main__":
    unittest.main()
