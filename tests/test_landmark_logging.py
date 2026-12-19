import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "client"))

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control import Detection
from hand_landmarks import HandLandmarks, joint_angle


class LandmarkLoggingTests(unittest.TestCase):
    def engine(self):
        engine = HandLandmarks.__new__(HandLandmarks)
        engine.mp = Mock()
        engine.task = Mock()
        engine.timestamp = -1
        engine.points = []
        engine.diagnostics = None
        hands, worlds = [], []
        for center in (.25, .75):
            hands.append([SimpleNamespace(x=center + (i - 10) * .005,
                                          y=.5 + (i % 4) * .01, z=i * .001)
                          for i in range(21)])
            worlds.append([SimpleNamespace(x=i * .01, y=i * .02, z=i * .003 + center)
                           for i in range(21)])
        engine.task.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=hands, hand_world_landmarks=worlds,
            handedness=[[SimpleNamespace(category_name="Left", score=.8)],
                        [SimpleNamespace(category_name="Right", score=.9)]],
        )
        return engine

    def test_logged_points_and_world_angles_belong_to_selected_hand(self):
        engine = self.engine()
        pose = engine.detect(np.zeros((480, 640, 3), dtype=np.uint8),
                             Detection("palm", .99, (.6, .35, .9, .7)), 1.)
        record = engine.diagnostics
        self.assertEqual(len(record["points"]), 21)
        self.assertEqual(record["handedness"], [{"label": "Right", "score": .9}])
        self.assertEqual(record["points"][5]["name"], "INDEX_FINGER_MCP")
        self.assertEqual(record["points"][9]["name"], "MIDDLE_FINGER_MCP")
        for i, point in enumerate(record["points"]):
            self.assertEqual(point["id"], i)
            self.assertAlmostEqual(point["normalized"]["x"], .75 + (i - 10) * .005)
            self.assertAlmostEqual(point["pixel"]["x"], point["normalized"]["x"] * 640)
            self.assertAlmostEqual(point["pixel"]["y"], point["normalized"]["y"] * 480)
            self.assertAlmostEqual(point["world"]["z"], i * .003 + .75)
        for name in ("index_angle", "middle_angle"):
            points = [tuple(record["points"][i]["world"][axis] for axis in ("x", "y", "z"))
                      for i in record["angle_landmarks"][name]]
            self.assertAlmostEqual(joint_angle(*points), getattr(pose, name))

    def test_missing_or_unmatched_hand_clears_all_previous_coordinates(self):
        for missing in (None, Detection("palm", .99, (.01, .01, .03, .03))):
            with self.subTest(detection=missing):
                engine = self.engine()
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                engine.detect(frame, Detection("palm", .99, (.6, .35, .9, .7)), 1.)
                self.assertIsNotNone(engine.diagnostics)
                self.assertIsNone(engine.detect(frame, missing, 2.))
                self.assertEqual(engine.points, [])
                self.assertIsNone(engine.diagnostics)


if __name__ == "__main__":
    unittest.main()
