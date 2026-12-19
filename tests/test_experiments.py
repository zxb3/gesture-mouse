import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/server"))

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_model import select
import fetch_hagrid


class ExperimentTests(unittest.TestCase):
    def test_selection_uses_validation_map_and_is_immutable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for size, score in ((416, 0.72), (320, 0.75)):
                run = root / f"yolo11n_{size}_val"
                run.mkdir()
                (run / "metrics.json").write_text(json.dumps({
                    "split": "val", "map50_95": score, "map50": 0.9,
                    "checkpoint": f"{size}/best.pt"}))
            self.assertEqual(select(root)["selected"]["imgsz"], 320)
            with self.assertRaises(FileExistsError):
                select(root)

    def test_selection_rejects_test_metrics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "yolo11n_416_val"
            run.mkdir()
            (run / "metrics.json").write_text('{"split":"test"}')
            with self.assertRaisesRegex(ValueError, "validation"):
                select(root)
            self.assertFalse((root / "selection.json").exists())

    def test_offline_download_checks_archive_integrity_without_network(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "hagrid-sample-30k-384p.zip"
            archive.write_bytes(b"fixture")
            metadata = archive.with_suffix(".source.json")
            metadata.write_text(json.dumps({"repo_id": "cj-mills/hagrid-sample-30k-384p",
                                            "revision": "abc123"}))
            argv = ["experiments/server/fetch_hagrid.py", "--offline", "--download-dir", str(root)]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                fetch_hagrid.main()
            self.assertEqual(len(json.loads(metadata.read_text())["sha256"]), 64)
            archive.write_bytes(b"corrupt")
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()), patch("sys.stderr", StringIO()):
                with self.assertRaises(SystemExit):
                    fetch_hagrid.main()


if __name__ == "__main__":
    unittest.main()
