import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "."))
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/landmarks"))
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/landmarks"))
import demo_landmarks
from audit_landmarks import EDGES
from demo_yolo_pose import PoseOnlyPredictor, YOLOPoseExtractor
from preview_camera import LatestCamera
from yolo_pose_features import encode_predictions


class PosePreviewRuntimeTests(unittest.TestCase):
    def test_pose_only_has_no_action_classifier_and_marks_its_mode(self):
        engine = SimpleNamespace(close=Mock())
        predictor = PoseOnlyPredictor(engine)
        features = np.zeros((2, 72), np.float32)
        self.assertEqual(predictor.classify(features)["confidence"], 0.)
        features[0, -1] = 1
        result = predictor.classify(features)
        self.assertEqual(result["meaning"], "pose_only")
        self.assertEqual(result["hand_count"], 1)
        self.assertFalse(result["system_input_sent"])
        self.assertFalse(hasattr(predictor, "model"))

    def test_action_mode_still_rejects_unpaired_pose_weights(self):
        with TemporaryDirectory() as folder:
            weights = Path(folder) / "pose.pt"
            weights.write_bytes(b"mismatched pose weights")
            with self.assertRaisesRegex(ValueError, "differ from training"):
                YOLOPoseExtractor(weights, {"model_sha256":"wrong"})

    def test_each_display_uses_current_pose_while_tcn_keeps_sample_interval(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            images = [np.full((120, 160, 3), i, np.uint8) for i in range(3)]
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = 30.
            capture.read.side_effect = [(True, image) for image in images] + [(False, None)]
            def extract(image):
                features = np.zeros((2, 72), np.float32)
                features[0, -1] = 1
                points = np.full((2, 21, 3), float(image[100, 100, 0]) / 10, np.float32)
                return features, points
            extractor = SimpleNamespace(process=Mock(side_effect=extract), close=Mock(), device="cpu")
            predictor = SimpleNamespace(extractor=extractor, config={"variant": "temporal"}, reset=Mock(),
                                        classify=Mock(return_value={"label": "D0X", "meaning": "non_gesture",
                                                                    "confidence": 1., "window_ready": True}))
            drawn = []
            def draw(image, points, *unused):
                drawn.append((int(image[100, 100, 0]), float(points[0, 0, 0])))
                image[0, 0] = 255
            args = SimpleNamespace(video=root / "fake.avi", camera=0, headless=False, no_mirror=False,
                                   sample_ms=100, conf=.6, weights=root / "classifier.pt", device="cpu",
                                   events=root / "events.jsonl", metrics=root / "metrics.json",
                                   snapshot_dir=root / "snapshots")
            with patch.object(cv2, "VideoCapture", return_value=capture), \
                    patch.object(cv2, "imshow"), patch.object(cv2, "putText"), \
                    patch.object(cv2, "waitKey", side_effect=[-1, ord("s"), -1]), \
                    patch.object(cv2, "getWindowProperty", return_value=1), \
                    patch.object(cv2, "destroyAllWindows"), \
                    patch.object(demo_landmarks, "draw_landmarks", side_effect=draw), redirect_stdout(StringIO()):
                demo_landmarks.run(args, predictor)
            self.assertEqual(extractor.process.call_count, 3)
            self.assertEqual(predictor.classify.call_count, 1)
            for (frame, coordinate), expected in zip(drawn, (0., .1, .2)):
                self.assertAlmostEqual(coordinate, expected)
                self.assertEqual(frame, round(expected * 10))
            snapshots = list(args.snapshot_dir.glob("*.png"))
            self.assertEqual(len(snapshots), 1)
            np.testing.assert_array_equal(cv2.imread(str(snapshots[0])), np.ones((120, 160, 3), np.uint8))
            record = json.loads(snapshots[0].with_suffix(".json").read_text())
            self.assertAlmostEqual(record["points"][0][0][0], .1)
            rows = [json.loads(s) for s in args.events.read_text().splitlines()]
            self.assertEqual([r["classifier_updated"] for r in rows], [True, False, False])

    def test_unreliable_or_out_of_frame_tip_is_not_connected(self):
        for outside in (False, True):
            with self.subTest(outside=outside):
                points = np.full((2, 21, 3), .5, np.float32)
                confidence = np.ones((2, 21), np.float32)
                if outside:points[0, 8, 0] = 1.2
                else:confidence[0, 8] = .1
                with patch.object(cv2, "line") as line, patch.object(cv2, "circle") as circle:
                    demo_landmarks.draw_landmarks(np.zeros((100, 100, 3), np.uint8),
                                                  points, [1, 0], confidence)
                self.assertEqual(circle.call_count, 20)
                self.assertEqual(line.call_count, len(EDGES) - 1)

    def test_latest_camera_discards_queued_frames_and_closes(self):
        done = Event()
        capture = Mock()
        capture.isOpened.return_value = True
        values = iter(range(1, 4))
        def read():
            try:return True, np.full((2, 2, 3), next(values), np.uint8)
            except StopIteration:
                done.set()
                return False, None
        capture.read.side_effect = read
        camera = LatestCamera(factory=lambda *unused: capture)
        try:
            self.assertTrue(done.wait(2))
            latest = camera.read()
            self.assertEqual(latest.index, 3)
            self.assertTrue((latest.image == 3).all())
            with self.assertRaises(OSError):camera.read()
        finally:camera.close()
        capture.release.assert_called_once()

    def test_camera_open_failure_is_propagated(self):
        capture = Mock()
        capture.isOpened.return_value = False
        camera = LatestCamera(factory=lambda *unused: capture)
        try:
            with self.assertRaisesRegex(OSError, "open webcam"):camera.read()
        finally:camera.close()
        capture.release.assert_called_once()

    def test_confidence_follows_selected_hand_order_without_changing_features(self):
        xy = np.array([[[200 + i * 2, 50 + i * 3] for i in range(21)],
                       [[80 + i * 2, 60 + i * 3] for i in range(21)]], np.float32)
        scores = np.array([[.8] * 21, [.5] * 21], np.float32)
        scores[1, 8] = .1
        engine = YOLOPoseExtractor.__new__(YOLOPoseExtractor)
        engine.pipeline = {"imgsz": 640, "box_confidence": .25, "palm_confidence": .25}
        engine.device = "cpu"
        engine.model = Mock()
        engine.model.predict.return_value = [SimpleNamespace(keypoints=SimpleNamespace(
            xy=torch.from_numpy(xy), conf=torch.from_numpy(scores)))]
        actual, _ = engine.process(np.zeros((240, 320, 3), np.uint8))
        expected, _ = encode_predictions(xy, scores, 320, 240, .25)
        np.testing.assert_array_equal(actual, expected)
        self.assertAlmostEqual(float(engine.point_confidence[0, 8]), .1)
        self.assertAlmostEqual(float(engine.point_confidence[1, 8]), .8)


if __name__ == "__main__":unittest.main()
