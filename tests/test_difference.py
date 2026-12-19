import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "client"))

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finger_control import FingerMouse, FingerPose


NEUTRAL = FingerPose((.5, .5), 170., 150., 1.)
LEFT_COUPLED = replace(NEUTRAL, index_angle=128., middle_angle=138.)
RIGHT_COUPLED = replace(NEUTRAL, index_angle=160., middle_angle=115.)


class DifferenceButtonTests(unittest.TestCase):
    def setUp(self):
        self.controller = FingerMouse(button_source="difference")
        self.now = 0.

    def feed(self, pose, seconds, fps=30):
        actions = []
        for _ in range(round(seconds * fps)):
            actions.extend(self.controller.update(pose, self.now))
            self.now += 1 / fps
        return actions

    def arm(self, fps=30):
        self.feed(NEUTRAL, .3, fps)
        self.assertTrue(self.controller.armed)

    def edges(self, actions):
        return [(a.kind, a.button) for a in actions if a.kind.startswith("button_")]

    def test_neutral_offset_and_equal_finger_motion_do_not_press(self):
        self.arm()
        self.assertEqual(self.controller.button_signal["neutral_difference_degrees"], -20)
        actions = self.feed(NEUTRAL, .5)
        actions += self.feed(replace(NEUTRAL, index_angle=150, middle_angle=130), .4)
        self.assertEqual(self.edges(actions), [])
        self.assertEqual(self.controller.button_signal["corrected_difference_degrees"], 0)

    def test_each_button_accepts_small_coupled_motion_at_different_frame_rates(self):
        for fps in (15, 30, 60):
            for pose, button in ((LEFT_COUPLED, "left"), (RIGHT_COUPLED, "right")):
                with self.subTest(fps=fps, button=button):
                    self.setUp()
                    self.arm(fps)
                    actions = self.feed(pose, .35, fps) + self.feed(NEUTRAL, .2, fps)
                    self.assertEqual(self.edges(actions), [("button_down", button), ("button_up", button)])

    def test_extending_other_finger_alone_cannot_press(self):
        self.arm()
        actions = self.feed(replace(NEUTRAL, middle_angle=180), .5)
        self.assertGreater(self.controller.button_signal["corrected_difference_degrees"], 20)
        self.assertEqual(self.edges(actions), [])

    def test_hold_uses_separate_release_threshold(self):
        self.arm()
        actions = self.feed(LEFT_COUPLED, .2)
        actions += self.feed(replace(NEUTRAL, index_angle=158, middle_angle=148), .2)
        self.assertEqual(self.edges(actions), [("button_down", "left")])
        released = self.feed(replace(NEUTRAL, index_angle=158, middle_angle=144), .2)
        self.assertEqual(self.edges(released), [("button_up", "left")])

    def test_loss_and_deep_double_bend_release_and_clear_calibration(self):
        for lost in (None, replace(NEUTRAL, index_angle=100, middle_angle=105)):
            with self.subTest(lost=lost):
                self.setUp()
                self.arm()
                self.feed(LEFT_COUPLED, .2)
                self.assertEqual(self.edges(self.feed(lost, .1)), [("button_up", "left")])
                self.assertFalse(self.controller.armed)
                self.assertIsNone(self.controller.button_signal)
                self.assertEqual(self.edges(self.feed(LEFT_COUPLED, .3)), [])
                self.arm()
                self.assertEqual(self.edges(self.feed(LEFT_COUPLED, .2)), [("button_down", "left")])

    def test_opposite_press_releases_first_button_before_pressing_second(self):
        self.arm()
        actions = self.feed(RIGHT_COUPLED, .2) + self.feed(LEFT_COUPLED, .4)
        self.assertEqual(self.edges(actions), [("button_down", "right"),
                                                ("button_up", "right"), ("button_down", "left")])

    def test_short_difference_glitch_cannot_press(self):
        self.arm()
        actions = self.feed(LEFT_COUPLED, .033) + self.feed(NEUTRAL, .2)
        self.assertEqual(self.edges(actions), [])


if __name__ == "__main__":
    unittest.main()
