"""Only generated images are used. No model or holdout access is required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from src import benchmark_views as bv


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "manifest.csv"
        self.file.write_text(
            "image_id,relative_path,group_id,split,label,subtype,audit_status\n"
            "v,x.png,g0,val,0,genuine_photo,accepted\n"
            "t,x.png,g1,test,1,edited_photo,accepted\n"
            "s,absent.png,g1,test,0,genuine_photo,needs_review\n"
            "e,x.png,g2,external,0,genuine_photo,accepted\n"
        )
        (self.root / "x.png").write_bytes(bv.fixture_images()[0].source)
        (self.root / "fixture.pth").write_bytes(b"fixture")

    def invoke(self, *extra):
        argv = ["benchmark_views", "--manifest", str(self.file), "--checkpoint",
                str(self.root / "fixture.pth"), "--output-dir", str(self.root), *extra]
        with patch("sys.argv", argv), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            bv.main()

    def test_cli_splits(self):
        with patch.object(bv, "load_cpu_checkpoint", return_value=(lambda x: np.arange(len(x)), "mock")):
            for name, folder, expected in [("val", "validation", "v"), ("test", "test", "t"),
                                             ("external", "external", "e")]:
                self.invoke(*([] if name == "val" else ["--split", name]), "--expected-images", "1")
                row = json.loads((self.root / folder / "scores.jsonl").read_text())
                self.assertEqual((row["split"], row["image_id"]), (name, expected))
                self.assertEqual(row["image_logit"], 3)
                self.assertEqual(row["global_only_logit"], 0)
                report = json.loads((self.root / folder / "benchmark.json").read_text())
                self.assertEqual((report["run_type"], report["timed_images"]), (folder, 1))

    def test_count_and_overwrite_before_loading(self):
        with patch.object(bv, "load_cpu_checkpoint") as checkpoint:
            with self.assertRaises(SystemExit):
                self.invoke("--split", "test", "--expected-images", "112")
            (self.root / "test").mkdir()
            with self.assertRaises(SystemExit):
                self.invoke("--split", "test")
            checkpoint.assert_not_called()

    def test_no_mislabeled_smoke_run(self):
        with self.assertRaises(SystemExit):
            with patch("sys.argv", ["benchmark_views", "--smoke", "--split", "external"]), redirect_stderr(StringIO()):
                bv.main()

    def test_no_group_or_id_leakage(self):
        base = self.file.read_text()
        for bad in (base.replace("g1,test", "g0,test"), base.replace("t,x.png", "v,x.png")):
            self.file.write_text(bad)
            with self.assertRaisesRegex(ValueError, "overlap"):
                bv.load_manifest(self.file, self.root, "test")

    def test_excludes_missing_paths_and_training(self):
        with self.assertRaises(ValueError):
            bv.load_manifest(self.file, self.root, "train")
        self.file.write_text(self.file.read_text().replace("t,x.png", "t,../x.png"))
        with self.assertRaisesRegex(ValueError, "relative"):
            bv.load_manifest(self.file, self.root, "test")
