import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "client"))

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finger_control import FingerMouse, FingerPose
from hand_landmarks import pose_from_landmarks
from control import MouseAction
from demo import release_buttons, send_action


NEUTRAL = FingerPose((.5, .5), 175., 175., 1.)
LEFT = replace(NEUTRAL, index_angle=85.)
RIGHT = replace(NEUTRAL, middle_angle=85.)


class FingerTests(unittest.TestCase):
    def setUp(self):
        self.controller = FingerMouse()
        self.now = 0.

    def feed(self, pose, seconds, fps=60):
        actions = []
        for _ in range(round(seconds * fps)):
            actions.extend(self.controller.update(pose, self.now))
            self.now += 1 / fps
        return actions

    def arm(self, fps=60):
        self.feed(NEUTRAL, .3, fps)
        self.assertTrue(self.controller.armed)

    def edges(self, actions):
        return [(a.kind, a.button) for a in actions if a.kind.startswith("button_")]

    def test_each_finger_has_one_press_and_one_release_at_different_frame_rates(self):
        for fps in (15, 30, 60):
            for pose, button in ((LEFT, "left"), (RIGHT, "right")):
                with self.subTest(fps=fps, button=button):
                    self.setUp()
                    self.arm(fps)
                    actions = self.feed(pose, .4, fps) + self.feed(pose, .5, fps)
                    actions += self.feed(NEUTRAL, .15, fps)
                    self.assertEqual(self.edges(actions), [("button_down", button), ("button_up", button)])

    def test_starting_with_curled_finger_and_short_glitch_cannot_press(self):
        self.assertEqual(self.edges(self.feed(LEFT, .5)), [])
        self.arm()
        self.assertEqual(self.edges(self.feed(LEFT, .033) + self.feed(NEUTRAL, .15)), [])

    def test_angle_hysteresis_does_not_release_held_button(self):
        self.arm()
        actions = self.feed(LEFT, .2)
        actions += self.feed(replace(LEFT, index_angle=135), .3)
        self.assertEqual(self.edges(actions), [("button_down", "left")])
        self.assertEqual(self.edges(self.feed(NEUTRAL, .15)), [("button_up", "left")])

    def test_moderate_bend_with_other_finger_slightly_bent_can_click(self):
        for fps in (15, 30, 60):
            for button in ("left", "right"):
                with self.subTest(fps=fps, button=button):
                    self.setUp()
                    neutral = replace(NEUTRAL, index_angle=150, middle_angle=142)
                    self.feed(neutral, .3, fps)
                    self.assertTrue(self.controller.armed)
                    pressed = replace(neutral, **{"index_angle" if button == "left" else "middle_angle": 125})
                    actions = self.feed(pressed, .2, fps)
                    # Angle jitter inside 130..140 must retain the held button.
                    actions += self.feed(replace(pressed, **{
                        "index_angle" if button == "left" else "middle_angle": 135}), .2, fps)
                    actions += self.feed(neutral, .2, fps)
                    self.assertEqual(self.edges(actions), [("button_down", button), ("button_up", button)])

    def test_loss_releases_and_requires_neutral_before_another_press(self):
        for pose in (LEFT, RIGHT):
            with self.subTest(pose=pose):
                self.setUp()
                self.arm()
                self.feed(pose, .2)
                released = self.controller.update(None, self.now)
                self.now += 1 / 60
                self.assertEqual([a.kind for a in released], ["button_up"])
                self.assertFalse(self.controller.armed)
                self.assertEqual(self.edges(self.feed(pose, .5)), [])
                self.arm()
                self.assertEqual([a.kind for a in self.feed(pose, .2) if a.kind != "move"], ["button_down"])

    def test_two_bent_fingers_release_and_do_not_generate_two_buttons(self):
        self.arm()
        self.feed(LEFT, .2)
        actions = self.feed(replace(LEFT, middle_angle=85), .3)
        self.assertEqual(self.edges(actions), [("button_up", "left")])
        self.assertFalse(self.controller.armed)

    def test_drag_can_move_while_left_stays_down(self):
        self.arm()
        actions = self.feed(LEFT, .3)
        moved = self.feed(replace(LEFT, center=(.65, .5)), .25)
        self.assertEqual(self.edges(actions + moved), [("button_down", "left")])
        self.assertGreater([a.position[0] for a in moved if a.kind == "move"][-1], .65)

    def test_double_click_can_rearm_without_long_startup_confirmation(self):
        self.arm()
        actions = self.feed(LEFT, .12) + self.feed(NEUTRAL, .09)
        actions += self.feed(LEFT, .12) + self.feed(NEUTRAL, .09)
        self.assertEqual(self.edges(actions), [("button_down", "left"), ("button_up", "left")] * 2)

    def test_scroll_mode_cannot_click_and_return_does_not_jump(self):
        self.arm()
        closed = replace(NEUTRAL, thumb_spread=.2)
        self.feed(closed, .3)
        self.assertEqual(self.controller.mode, "scroll")
        before = self.controller._position
        scrolled = self.feed(replace(closed, center=(.5, .75)), .4)
        self.assertTrue(any(a.kind == "scroll" and a.steps < 0 for a in scrolled))
        self.assertEqual(self.edges(self.feed(replace(closed, index_angle=85), .3)), [])
        self.feed(replace(NEUTRAL, center=(.5, .75)), .3)
        moved = self.feed(replace(NEUTRAL, center=(.5, .75)), .2)
        self.assertEqual(self.controller.mode, "move")
        self.assertEqual(moved[-1].position, before)

    def test_loss_reentry_preserves_cursor_and_capture_stall_cancels_pending_press(self):
        self.arm()
        self.feed(replace(NEUTRAL, center=(.6, .5)), .2)
        before = self.controller._position
        self.controller.update(None, self.now)
        self.now += .02
        self.feed(replace(NEUTRAL, center=(.8, .7)), .3)
        self.assertEqual(self.controller._position, before)
        self.feed(LEFT, .03)
        self.now += 1
        self.assertEqual(self.edges(self.controller.update(LEFT, self.now)), [])
        self.assertFalse(self.controller.armed)

    def test_fingertip_motion_does_not_change_palm_center(self):
        points = [(i * .01, i * .02, i * .003) for i in range(21)]
        # Avoid a degenerate palm; collinear joints are a valid straight finger.
        first = pose_from_landmarks(points, 640, 480)
        points[7] = (.2, .3, .1)
        points[11] = (.25, .25, .08)
        second = pose_from_landmarks(points, 640, 480)
        self.assertEqual(first.center, second.center)
        self.assertNotEqual(first.index_angle, second.index_angle)

    def test_invalid_pose_releases_and_reversed_time_is_rejected(self):
        self.arm()
        self.feed(LEFT, .2)
        self.assertEqual(self.edges(self.controller.update(replace(LEFT, index_angle=float("nan")), self.now)),
                         [("button_up", "left")])
        self.controller.update(NEUTRAL, 2.)
        with self.assertRaises(ValueError):
            self.controller.update(NEUTRAL, 1.)

    def test_os_button_mapping_and_release_bypass_corner_failsafe(self):
        mouse = Mock(FAILSAFE=True)
        for button in ("left", "right"):
            send_action(mouse, MouseAction("button_down", button=button), (1920, 1080))
            mouse.mouseDown.assert_called_with(button=button, _pause=False)
        held = {"left", "right"}
        def on_release(**kwargs):
            self.assertFalse(mouse.FAILSAFE)
        mouse.mouseUp.side_effect = on_release
        release_buttons(mouse, held)
        self.assertEqual(held, set())
        self.assertTrue(mouse.FAILSAFE)


if __name__ == "__main__":
    unittest.main()
