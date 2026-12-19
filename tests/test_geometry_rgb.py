import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgb_model import RGBGestureNet
from train_rgb import RGBClips, encode_box_geometry


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_residual_preserves_rgb_initialization_and_can_learn(self):
        torch.manual_seed(42)
        original = RGBGestureNet().eval()
        torch.manual_seed(42)
        fused = RGBGestureNet(use_geometry=True).eval()
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, fused.state_dict()[name], rtol=0, atol=0)
        clips, geometry = torch.randn(2, 4, 3, 32, 32), torch.randn(2, 4, 4)
        torch.testing.assert_close(original(clips), fused(clips, geometry), rtol=0, atol=0)
        torch.nn.functional.cross_entropy(fused(clips, geometry), torch.tensor([3, 4])).backward()
        self.assertGreater(float(fused.geometry.weight.grad.abs().sum()), 0)

    def test_geometry_contract_rejects_missing_or_wrong_window(self):
        clips = torch.randn(2, 4, 3, 32, 32)
        with self.assertRaises(ValueError):
            RGBGestureNet(use_geometry=True)(clips)
        with self.assertRaises(ValueError):
            RGBGestureNet(use_geometry=True)(clips, torch.zeros(2, 3, 4))
        with self.assertRaises(ValueError):
            RGBGestureNet()(clips, torch.zeros(2, 4, 4))

    def test_cached_geometry_predictions_match_full_clip(self):
        model = RGBGestureNet(use_geometry=True).eval()
        torch.nn.init.normal_(model.geometry.weight, std=.1)
        clips, geometry = torch.randn(1, 4, 3, 32, 32), torch.randn(1, 4, 4)
        with torch.inference_mode():
            cached = torch.stack([model.encoder(clips[:, i]) for i in range(4)], dim=1)
            torch.testing.assert_close(model(clips, geometry), model.classify_features(cached, geometry), rtol=1e-4, atol=1e-5)
            features = torch.randn(1, 12, 128)
            before = torch.randn(1, 12, 4)
            after = before.clone();after[:, 7:] += 10
            a = model.temporal((features + model.geometry(before)).transpose(1, 2))
            b = model.temporal((features + model.geometry(after)).transpose(1, 2))
            torch.testing.assert_close(a[:, :, :7], b[:, :, :7])

    def test_box_encoding_preserves_scale_and_reflects_horizontal_position(self):
        record = {"mode": "detected", "crop_box": [40, 20, 80, 60], "source_size": [100, 80]}
        encoded = encode_box_geometry(record)
        self.assertAlmostEqual(encoded[0], .2)
        self.assertAlmostEqual(encoded[1], 0.)
        self.assertAlmostEqual(encoded[2], np.log(.4))
        self.assertEqual(encoded[3], 1.)
        flipped = encode_box_geometry(record, flip=True)
        self.assertAlmostEqual(flipped[0], -.2)
        self.assertEqual(flipped[1:], encoded[1:])
        self.assertEqual(encode_box_geometry({"mode": "full_frame"}), (0., 0., 0., 0.))

    def test_dataset_flip_changes_both_box_direction_and_swipe_label(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);video = "1CM1_1_R_#1";(root / video).mkdir()
            for index in (1, 2):
                cv2.imwrite(str(root / video / f"{video}_{index:06d}.jpg"), np.zeros((20, 20, 3), dtype=np.uint8))
            manifest = root / "clips.jsonl"
            manifest.write_text(json.dumps({"video":video,"group":"1CM1_1","split":"train","label":"G05","label_id":7,"frame_indices":[1,2]})+'\n')
            pipeline = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
            fingerprint = hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()
            (root / "crop_manifest.json").write_text(json.dumps({"status":"complete","audit_limit":None,"pipeline":pipeline,"pipeline_sha256":fingerprint}))
            records = [{"video":video,"frame":1,"mode":"detected","crop_box":[40,20,80,60],"source_size":[100,80]},
                       {"video":video,"frame":2,"mode":"full_frame"}]
            (root / "crop_records.jsonl").write_text(''.join(json.dumps(row)+'\n' for row in records))
            dataset = RGBClips(manifest, root, "train", size=16, augment=True, with_geometry=True)
            with patch('train_rgb.random.random', return_value=0.), patch('train_rgb.random.uniform', return_value=1.):
                _, label, geometry = dataset[0]
            self.assertEqual(label, 8)
            self.assertAlmostEqual(float(geometry[0, 0]), -.2, places=6)
            self.assertTrue(torch.equal(geometry[1], torch.zeros(4)))


if __name__ == "__main__":
    unittest.main()
