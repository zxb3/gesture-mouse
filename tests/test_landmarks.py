import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/landmarks"))
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/landmarks"))
from ipn_data import LABELS, sha256
from landmark_features import encode_hand, fingerprint, load_cache, mirror_features
from landmark_model import LandmarkGestureNet
from train_landmarks import LandmarkClips


class LandmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def fixture(self, root):
        rows, videos, indices = [], [], []
        for group, split in ((1, "train"), (2, "val")):
            video = f"1CM1_{group}_R_#{group}"
            videos.append(video);indices.append(1)
            for i, label in enumerate(LABELS):
                rows.append({"video": video, "group": f"1CM1_{group}", "split": split,
                             "label": label, "label_id": i, "frame_indices": [1] * 16})
        manifest = root / "clips.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        features = np.random.default_rng(1).normal(size=(2, 2, 72)).astype(np.float32)
        features[..., -1] = 1
        np.savez_compressed(root / "landmarks.npz", videos=np.asarray(videos), frames=np.asarray(indices), features=features)
        pipeline = {"manifest_sha256": sha256(manifest)}
        metadata = {"status": "complete", "audit_only": False, "frames": 2, "pipeline": pipeline,
                    "pipeline_sha256": fingerprint(pipeline), "data_sha256": sha256(root / "landmarks.npz")}
        (root / "landmark_manifest.json").write_text(json.dumps(metadata))
        return manifest, metadata

    def test_mirror_features_match_mirrored_landmarks(self):
        points = np.random.default_rng(2).uniform(.2, .7, (21, 3)).astype(np.float32)
        mirrored = points.copy();mirrored[:, 0] = 1 - mirrored[:, 0]
        a = encode_hand(points, 320, 240)
        b = encode_hand(mirrored, 320, 240)
        np.testing.assert_allclose(mirror_features(a), b, atol=2e-6)
        np.testing.assert_array_equal(mirror_features(mirror_features(a)), a)

    def test_local_pose_is_translation_and_uniform_scale_invariant(self):
        points = np.random.default_rng(3).uniform(.1, .3, (21, 3)).astype(np.float32)
        a = encode_hand(points, 320, 240)
        b = encode_hand(points * 1.5 + [.1, .05, .02], 320, 240)
        np.testing.assert_allclose(a[:68], b[:68], atol=2e-6)
        self.assertNotEqual(a[68], b[68])
        self.assertEqual(a[-1], 1.)
        np.testing.assert_array_equal(encode_hand(np.zeros((21, 3)), 320, 240), np.zeros(72))

    def test_hand_order_and_missing_hand_values_cannot_change_pooled_features(self):
        model = LandmarkGestureNet().eval()
        values = torch.randn(2, 8, 2, 72);values[..., -1] = 1
        torch.testing.assert_close(model(values), model(values.flip(2)))
        values[:, :, 1, -1] = 0
        changed = values.clone();changed[:, :, 1, :71] += 20
        torch.testing.assert_close(model(values), model(changed))
        torch.testing.assert_close(model.encode_frames(torch.zeros_like(values)), torch.zeros(2, 8, 128))

    def test_temporal_features_are_causal_and_cached_encoding_matches_batch(self):
        model = LandmarkGestureNet().eval()
        values = torch.randn(1, 16, 2, 72);values[..., -1] = 1
        with torch.inference_mode():
            features = model.encode_frames(values)
            cached = torch.cat([model.encode_frames(values[:, i:i+1]) for i in range(16)], dim=1)
            torch.testing.assert_close(model(values), model.classify_features(cached))
            changed = features.clone();changed[:, 8:] += 10
            torch.testing.assert_close(model.temporal(features.transpose(1, 2))[:, :, :8],
                                       model.temporal(changed.transpose(1, 2))[:, :, :8])
        model.train();model(values).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_mean_model_is_time_order_invariant(self):
        model = LandmarkGestureNet("mean").eval()
        values = torch.randn(1, 16, 2, 72);values[..., -1] = 1
        torch.testing.assert_close(model(values), model(values.flip(1)))

    def test_cache_rejects_audit_fingerprint_and_data_corruption(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);manifest, metadata = self.fixture(root)
            with self.assertRaises(ValueError):
                load_cache(root, sha256(manifest), "wrong fingerprint")
            metadata["audit_only"] = True
            (root / "landmark_manifest.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "non-audit"):
                load_cache(root, sha256(manifest))
            metadata["audit_only"] = False
            (root / "landmark_manifest.json").write_text(json.dumps(metadata))
            with (root / "landmarks.npz").open("ab") as stream:stream.write(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_cache(root, sha256(manifest))

    def test_dataset_mirroring_swaps_swipes_and_preserves_click_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);manifest, _ = self.fixture(root)
            dataset = LandmarkClips(manifest, root, "train", augment=True)
            with patch("train_landmarks.random.random", return_value=0.):
                features, label = dataset[7]
                self.assertEqual(label, 8)
                self.assertEqual(dataset[3][1], 3)
            np.testing.assert_array_equal(features.numpy(), mirror_features(dataset.clips[7]))

    def test_one_epoch_training_saves_reloadable_checkpoint_and_keeps_all_classes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);manifest, _ = self.fixture(root)
            script = Path(__file__).resolve().parents[1] / "experiments/landmarks/train_landmarks.py"
            result = subprocess.run([sys.executable, str(script), "--manifest", str(manifest), "--cache", str(root),
                                     "--output", str(root / "run"), "--epochs", "1", "--batch", "14"],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            saved = torch.load(root / "run/best.pt", weights_only=True)
            model = LandmarkGestureNet(saved["config"]["variant"])
            model.load_state_dict(saved["model"])
            fit = json.loads((root / "run/fit.json").read_text())
            self.assertEqual(sum(row["support"] for row in fit["scores"]["val"]["per_class"].values()), 14)
            self.assertFalse(fit["test_opened"])


if __name__ == "__main__":
    unittest.main()
