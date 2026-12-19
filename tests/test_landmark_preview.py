import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/landmarks"))
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/landmarks"))
from demo_landmarks import LandmarkExtractor, LandmarkPredictor
from ipn_data import LABELS
from landmark_features import fingerprint
from landmark_model import LandmarkGestureNet


class Extractor:
    def __init__(self, features):self.features = iter(features)
    def process(self, image):return next(self.features), np.zeros((2, 21, 3), np.float32)
    def close(self):pass


class LandmarkPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_cached_preview_matches_full_window_and_resets(self):
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "classifier.pt"
            config = {"variant": "temporal", "labels": list(LABELS), "clip_length": 3,
                      "landmark_estimator": {}, "pipeline_sha256": fingerprint({})}
            model = LandmarkGestureNet().eval()
            torch.save({"config": config, "model": model.state_dict()}, checkpoint)
            features = np.random.default_rng(1).normal(size=(3, 2, 72)).astype(np.float32)
            features[..., -1] = 1;features[1] = 0
            predictor = LandmarkPredictor(checkpoint, extractor=Extractor(features))
            for index in range(3):
                result, _, _ = predictor.predict(np.zeros((32, 32, 3), np.uint8))
                self.assertEqual(result["window_ready"], index == 2)
                self.assertFalse(result["system_input_sent"])
                self.assertEqual(result["hand_count"], 0 if index == 1 else 2)
            with torch.inference_mode():expected = model(torch.from_numpy(features).unsqueeze(0)).softmax(1)[0]
            self.assertEqual(result["label"], LABELS[expected.argmax().item()])
            self.assertAlmostEqual(result["confidence"], expected.max().item(), places=5)
            predictor.reset();self.assertEqual(len(predictor.features), 0)

    def test_wrong_task_model_is_rejected_before_sdk_loading(self):
        with TemporaryDirectory() as folder:
            weights = Path(folder) / "wrong.task";weights.write_bytes(b"wrong task")
            with self.assertRaisesRegex(ValueError, "model differs"):
                LandmarkExtractor(weights, {"model_sha256": "expected hash"})

    def test_tampered_feature_contract_is_rejected(self):
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "classifier.pt"
            torch.save({"config": {"labels": list(LABELS), "landmark_estimator": {}, "pipeline_sha256": "wrong"}}, checkpoint)
            with self.assertRaisesRegex(ValueError, "pipeline fingerprint"):
                LandmarkPredictor(checkpoint, extractor=Extractor([]))


if __name__ == "__main__":unittest.main()
