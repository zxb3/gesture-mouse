import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "client"))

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
from finger_control import FingerPose
from hand_landmarks import landmark_record
import demo
import camera_preview


class VideoTests(unittest.TestCase):
    def make_video(self, path, count=8):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(count):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        finally:
            writer.release()

    def test_headless_video_outputs_metrics_without_model_or_mouse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = SimpleNamespace(mouse=False, stream=None, video=video, headless=True, control="gestures",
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
            with patch.object(sys, "argv", ["client/camera_preview.py", "--stream", str(video), "--probe"]), redirect_stdout(output):
                camera_preview.main()
            result = json.loads(output.getvalue())
            self.assertTrue(result["ok"])
            self.assertEqual((result["width"], result["height"]), (160, 120))

    def finger_args(self, root, video, mouse=False):
        return SimpleNamespace(mouse=mouse, stream=None, video=video, headless=not mouse,
                               control="fingers", bend_angle=110, release_angle=145, press_ms=70,
                               landmark_model=root / "fake.task", click_conf=.75,
                               weights=root / "fake.pt", device="cpu", imgsz=416,
                               metrics=root / "metrics.json", events=root / "events.jsonl")

    def test_finger_video_replay_uses_source_time_and_logs_button_edges(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = self.finger_args(root, video)
            poses = [FingerPose((.5, .5), 175, 175, 1)] * 3
            poses += [FingerPose((.5, .5), 85, 175, 1)] * 3
            poses += [FingerPose((.5, .5), 175, 175, 1)] * 2
            diagnostics = landmark_record([(.25, .5, .01)] * 21,
                                          [(.01, .02, .03)] * 21, 160, 120,
                                          [{"label": "Right", "score": .9}])
            with patch.object(demo, "predict", return_value=[]), patch.object(demo, "HandLandmarks") as engine, \
                    redirect_stdout(StringIO()):
                engine.return_value.detect.side_effect = poses
                engine.return_value.diagnostics = diagnostics
                demo.run(None, args)
                engine.return_value.close.assert_called_once()
            result = json.loads(args.metrics.read_text())
            self.assertEqual(result["suggested_actions"]["button_down"], 1)
            self.assertEqual(result["suggested_actions"]["button_up"], 1)
            self.assertEqual(result["executed_actions"], {})
            rows = [json.loads(row) for row in args.events.read_text().splitlines()]
            self.assertAlmostEqual(rows[-1]["source_seconds"], .7)
            downs = [a for row in rows for a in row["suggested_actions"] if a["kind"] == "button_down"]
            self.assertEqual(downs[0]["button"], "left")
            self.assertEqual(rows[-1]["landmarks"], diagnostics)
            self.assertEqual(rows[-1]["landmarks"]["points"][5]["pixel"], {"x": 40., "y": 60.})
            self.assertFalse(rows[-1]["mirrored"])
            self.assertTrue(all(row["executed_actions"] == [] for row in rows))

    def test_exit_releases_a_held_os_button(self):
        # All desktop calls are mocked. No physical input is sent by this test.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video, count=12)
            args = self.finger_args(root, video, mouse=True)
            poses = [FingerPose((.5, .5), 175, 175, 1)] * 5
            poses += [FingerPose((.5, .5), 85, 175, 1)] * 7
            from unittest.mock import Mock
            mouse = Mock(FAILSAFE=True, FailSafeException=type("FailSafeException", (Exception,), {}))
            mouse.size.return_value = (1920, 1080)
            mouse.position.return_value = (960, 540)
            with patch.dict(sys.modules, {"pyautogui": mouse}), \
                    patch.object(demo, "predict", return_value=[]), patch.object(demo, "HandLandmarks") as engine, \
                    patch.object(cv2, "namedWindow"), patch.object(cv2, "imshow"), \
                    patch.object(cv2, "waitKey", side_effect=[32] + [-1] * 11), \
                    patch.object(cv2, "getWindowProperty", return_value=1), \
                    patch.object(cv2, "destroyAllWindows"), redirect_stdout(StringIO()):
                engine.return_value.detect.side_effect = poses
                engine.return_value.diagnostics = None
                demo.run(None, args)
            mouse.mouseDown.assert_called_once_with(button="left", _pause=False)
            mouse.mouseUp.assert_called_once_with(button="left", _pause=False)
            self.assertTrue(mouse.FAILSAFE)
            result = json.loads(args.metrics.read_text())
            self.assertEqual(result["executed_actions"]["button_down"], 1)
            self.assertEqual(result["executed_actions"]["button_up"], 1)
            rows = [json.loads(row) for row in args.events.read_text().splitlines()]
            self.assertEqual(rows[-1]["reason"], "shutdown")
            downs = [a for row in rows for a in row["executed_actions"] if a["kind"] == "button_down"]
            self.assertEqual([a["button"] for a in downs], ["left"])

    def test_difference_replay_logs_calibration_and_coupled_finger_click(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = self.finger_args(root, video)
            args.button_source = "difference"
            neutral = FingerPose((.5, .5), 175, 150, 1)
            poses = [neutral] * 3 + [FingerPose((.5, .5), 128, 138, 1)] * 3 + [neutral] * 2
            with patch.object(demo, "predict", return_value=[]), patch.object(demo, "HandLandmarks") as engine, \
                    redirect_stdout(StringIO()):
                engine.return_value.detect.side_effect = poses
                engine.return_value.diagnostics = None
                demo.run(None, args)
            rows = [json.loads(s) for s in args.events.read_text().splitlines()]
            self.assertEqual(rows[4]["button_signal"]["neutral_difference_degrees"], -25)
            self.assertEqual(rows[4]["button_signal"]["corrected_difference_degrees"], 35)
            self.assertEqual(rows[4]["button_thresholds"]["source"], "difference")
            edges = [(a["kind"], a["button"]) for r in rows for a in r["suggested_actions"]
                     if a["kind"].startswith("button_")]
            self.assertEqual(edges, [("button_down", "left"), ("button_up", "left")])

    def test_preview_records_video_and_events_without_executing_mouse_actions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "fixture.avi"
            self.make_video(video)
            args = SimpleNamespace(mouse=False, stream=None, video=video, headless=False, control="gestures",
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
