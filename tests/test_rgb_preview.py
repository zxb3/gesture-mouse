import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/rgb_model"))
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import json
import sys
import unittest

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/rgb_model"))
from crop_rgb import crop_image
from demo_rgb import RGBPredictor
from ipn_data import LABELS, sha256
from preview_crop_rgb import PreviewCropper
from rgb_model import RGBGestureNet


class Detector:
    def __init__(self, boxes):
        self.boxes = iter(boxes)

    def predict(self, image, **kwargs):
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor(next(self.boxes))))]


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def fixture(self, root):
        weights = root / "detector.pt"
        weights.write_bytes(b"test detector; never loaded")
        pipeline = {"manifest_sha256": "fixture", "detector_sha256": sha256(weights),
                    "crop_code_sha256": sha256(Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline/crop_rgb.py"),
                    "hold_frames": 0, "scale": 1.5, "conf": .25, "detector_imgsz": 416}
        fingerprint = hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()
        metadata = root / "crop_manifest.json"
        metadata.write_text(json.dumps({"status": "complete", "audit_limit": None,
                                        "pipeline": pipeline, "pipeline_sha256": fingerprint}))
        config = {"manifest_sha256": "fixture", "input_pipeline_sha256": fingerprint,
                  "labels": list(LABELS), "input_view": "hand_crop", "imgsz": 32,
                  "variant": "temporal", "clip_length": 3, "geometry": True}
        return config, metadata, weights

    def test_current_crop_matches_cache_pixels_and_missing_box_has_zero_geometry(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, metadata, weights = self.fixture(root)
            cropper = PreviewCropper(config, metadata, weights, detector=Detector([[[5, 8, 21, 24]], []]))
            image = np.random.default_rng(1).integers(0, 256, (32, 40, 3), dtype=np.uint8)
            actual, geometry, record = cropper.prepare(image)
            target = root / "cache.jpg"
            cv2.imwrite(str(target), crop_image(image, record["crop_box"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            np.testing.assert_array_equal(actual, cv2.imread(str(target)))
            self.assertEqual(geometry[-1], 1.)
            fallback, geometry, record = cropper.prepare(image)
            self.assertEqual(record["mode"], "full_frame")
            self.assertEqual(geometry, (0., 0., 0., 0.))
            self.assertEqual(fallback.shape, image.shape)

    def test_pipeline_and_weight_mismatches_are_rejected_before_detector_loading(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, metadata, weights = self.fixture(root)
            weights.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "Detector weights differ"):
                PreviewCropper(config, metadata, weights)
            config["input_pipeline_sha256"] = "wrong pipeline"
            with self.assertRaisesRegex(ValueError, "preprocessing differs"):
                PreviewCropper(config, metadata, weights)

    def test_cached_predictions_match_batch_model_with_aligned_geometry_and_reset(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, metadata, weights = self.fixture(root)
            detector_boxes = [[[4, 4, 20, 20]], [], [[12, 6, 30, 24]]]
            cropper = PreviewCropper(config, metadata, weights, detector=Detector(detector_boxes))
            reference = PreviewCropper(config, metadata, weights, detector=Detector(detector_boxes))
            model = RGBGestureNet(use_geometry=True).eval()
            torch.nn.init.normal_(model.geometry.weight, std=.1)
            checkpoint = root / "classifier.pt"
            torch.save({"config": config, "model": model.state_dict()}, checkpoint)
            predictor = RGBPredictor(checkpoint, cropper=cropper)
            clips, geometry = [], []
            for index in range(3):
                image = np.random.default_rng(index).integers(0, 256, (32, 40, 3), dtype=np.uint8)
                label, confidence, ready = predictor.predict(image)
                self.assertEqual(ready, index == 2)
                cropped, encoded, _ = reference.prepare(image)
                rgb = cv2.cvtColor(cv2.resize(cropped, (32, 32)), cv2.COLOR_BGR2RGB)
                clips.append(torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 127.5 - 1.)
                geometry.append(encoded)
            with torch.inference_mode():
                expected = model(torch.stack(clips).unsqueeze(0), torch.tensor([geometry])).softmax(1)[0]
            self.assertEqual(label, LABELS[expected.argmax().item()])
            self.assertAlmostEqual(confidence, expected.max().item(), places=5)
            predictor.reset()
            self.assertEqual(len(predictor.features), 0)
            self.assertEqual(len(predictor.geometries), 0)
            self.assertEqual(cropper.frame, 0)

    def test_crop_checkpoint_requires_explicit_matching_preprocessing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, _, _ = self.fixture(root)
            checkpoint = root / "classifier.pt"
            torch.save({"config": config, "model": RGBGestureNet(use_geometry=True).state_dict()}, checkpoint)
            with self.assertRaisesRegex(ValueError, "require --crop-metadata"):
                RGBPredictor(checkpoint)


if __name__ == "__main__":
    unittest.main()
