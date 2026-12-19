import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/rgb_model"))
from pathlib import Path
import json
import sys
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/rgb_model"))
from rgb_model import CausalBlock, RGBGestureNet
from train_rgb import RGBClips, scores
from select_rgb_model import select


class RGBModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_all_variants_can_backpropagate(self):
        for variant in ("frame", "mean", "temporal"):
            with self.subTest(variant=variant):
                model = RGBGestureNet(variant=variant)
                output = model(torch.randn(2, 4, 3, 32, 32))
                self.assertEqual(tuple(output.shape), (2, 14))
                torch.nn.functional.cross_entropy(output, torch.tensor([3, 4])).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_temporal_layer_cannot_use_future_features(self):
        block = CausalBlock(128, dilation=2).eval()
        values = torch.randn(2, 128, 12)
        changed = values.clone()
        changed[:, :, 7:] += 10.
        with torch.inference_mode():
            torch.testing.assert_close(block(values)[:, :, :7], block(changed)[:, :, :7])

    def test_cached_frame_features_match_full_clip(self):
        model = RGBGestureNet().eval()
        clip = torch.randn(1, 4, 3, 32, 32)
        with torch.inference_mode():
            features = torch.stack([model.encoder(clip[:, i]) for i in range(4)], dim=1)
            torch.testing.assert_close(model(clip), model.classify_features(features), rtol=1e-4, atol=1e-5)

    def test_macro_f1_includes_missing_classes(self):
        matrix = torch.zeros(14, 14, dtype=torch.long)
        matrix[3, 3] = 2
        result = scores(matrix.numpy())
        self.assertEqual(result["accuracy"], 1.)
        self.assertAlmostEqual(result["macro_f1"], 1 / 14)
        self.assertEqual(result["per_class"]["G01"]["support"], 2)

    def test_mirror_augmentation_swaps_swipes_but_preserves_click_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = "1CM1_1_R_#1"
            (root / video).mkdir()
            cv2.imwrite(str(root / video / f"{video}_000001.jpg"), np.zeros((8, 8, 3), dtype=np.uint8))
            manifest = root / "clips.jsonl"
            for label, label_id, expected in (("G05", 7, 8), ("G01", 3, 3)):
                manifest.write_text(json.dumps({"video": video, "group": "1CM1_1", "split": "train",
                                                 "label": label, "label_id": label_id,
                                                 "frame_indices": [1, 1]}) + "\n")
                dataset = RGBClips(manifest, root, "train", size=8, augment=True)
                with patch("train_rgb.random.random", return_value=0.), patch("train_rgb.random.uniform", return_value=1.):
                    _, target = dataset[0]
                self.assertEqual(target, expected)

    def test_selection_uses_validation_and_rejects_test_metrics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for variant, score in (("frame", .4), ("mean", .6), ("temporal", .5)):
                run = root / f"{variant}_seed42"
                run.mkdir()
                (run / "config.json").write_text(json.dumps({"variant": variant, "seed": 42,
                                                             "parameters": 10, "manifest_sha256": "same"}))
                (run / "best_validation.json").write_text(json.dumps({"macro_f1": score, "split": "val"}))
                (run / "best.pt").write_bytes(b"fixture only")
                (run / "test.json").write_text(json.dumps({"macro_f1": 1. if variant == "frame" else 0.}))
            result = select(root, root / "selection.json")
            self.assertEqual(result["selected"]["variant"], "mean")
            self.assertFalse(result["test_used_for_selection"])
            (root / "mean_seed42/best_validation.json").write_text(json.dumps({"macro_f1": .6, "split": "test"}))
            with self.assertRaises(ValueError):
                select(root, root / "another.json")

    def test_epoch_resume_preserves_optimizer_schedule_and_random_sequence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "clips.jsonl"
            rows = []
            for group, split in ((1, "train"), (2, "val")):
                video = f"1CM1_{group}_R_#{group}"
                (root / video).mkdir()
                image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
                cv2.imwrite(str(root / video / f"{video}_000001.jpg"), image)
                for index, label in enumerate(("D0X", "B0A", "B0B", "G01", "G02", "G03", "G04", "G05",
                                               "G06", "G07", "G08", "G09", "G10", "G11")):
                    rows.append(dict(video=video, group=f"1CM1_{group}", split=split,
                                     label=label, label_id=index, frame_indices=[1, 1]))
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            script = Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline/train_rgb.py"
            common = [sys.executable, "-X", "utf8", str(script), "train", "--manifest", str(manifest),
                      "--frames", str(root), "--epochs", "2", "--batch", "14", "--imgsz", "32", "--threads", "2"]
            def run(output, extra=()):
                result = subprocess.run(common + ["--output", str(output), *extra], capture_output=True,
                                        text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run(root / "full")
            run(root / "resumed", ["--max-epochs-this-run", "1"])
            run(root / "resumed", ["--resume"])
            first = torch.load(root / "full/last.pt", weights_only=True)
            second = torch.load(root / "resumed/last.pt", weights_only=True)
            self.assertEqual(second["epoch"], 2)
            self.assertEqual([row["epoch"] for row in second["history"]], [1, 2])
            self.assertEqual(first["scheduler"], second["scheduler"])
            for key in first["model"]:
                torch.testing.assert_close(first["model"][key], second["model"][key], rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
