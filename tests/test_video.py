from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control import Detection
import demo
import camera_preview


class VideoTests(unittest.TestCase):
    def make_video(self, path):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(8):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        finally:
            writer.release()

    def test_headless_video_outputs_metrics_without_model_or_mouse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = SimpleNamespace(mouse=False, stream=None, video=video, headless=True,
                                   click_conf=0.75, weights=root / "not-a-real-model.pt",
                                   device="cpu", imgsz=416, metrics=root / "metrics.json")
            predictions = [[Detection(gesture, 0.99, (0.3, 0.3, 0.7, 0.7))]
                           for gesture in ["one"] * 3 + ["ok"] * 5]
            with patch.object(demo, "predict", side_effect=predictions), redirect_stdout(StringIO()):
                demo.run(None, args)
            result = json.loads(args.metrics.read_text())
            self.assertEqual(result["frames"], 8)
            self.assertEqual(result["suggested_actions"], {"move": 1, "click": 1})
            self.assertGreater(result["pipeline_fps"], 0)
            self.assertIn("first_frame", result["prediction_ms"])

    def test_camera_probe_can_decode_one_frame(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / "fixture.avi"
            self.make_video(video)
            output = StringIO()
            with patch.object(sys, "argv", ["camera_preview.py", "--stream", str(video), "--probe"]), redirect_stdout(output):
                camera_preview.main()
            result = json.loads(output.getvalue())
            self.assertTrue(result["ok"])
            self.assertEqual((result["width"], result["height"]), (160, 120))

    def test_preview_records_video_and_events_without_executing_mouse_actions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = SimpleNamespace(mouse=False, stream=None, video=video, headless=False,
                                   click_conf=0.75, weights=root / "fixture.pt", device="cpu",
                                   imgsz=416, metrics=root / "metrics.json", record=root / "preview.mp4",
                                   events=root / "events.jsonl")
            with patch.object(demo, "predict", return_value=[]), \
                    patch.object(cv2, "namedWindow"), patch.object(cv2, "imshow"), \
                    patch.object(cv2, "waitKey", return_value=-1), \
                    patch.object(cv2, "getWindowProperty", return_value=1), \
                    patch.object(cv2, "destroyAllWindows"), redirect_stdout(StringIO()):
                demo.run(None, args)
            events = [json.loads(row) for row in args.events.read_text().splitlines()]
            self.assertEqual(len(events), 8)
            self.assertTrue(all(not event["mouse_enabled"] for event in events))
            self.assertEqual(json.loads(args.metrics.read_text())["executed_actions"], {})
            capture = cv2.VideoCapture(str(args.record))
            try:
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
