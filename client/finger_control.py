"""Time-based palm motion and individual finger buttons; no OS dependencies."""
from dataclasses import dataclass
from math import exp, isfinite, trunc
from statistics import median

from control import MouseAction, ROI_MARGIN


DEFAULT_BEND_ANGLE = 130
DEFAULT_RELEASE_ANGLE = 140


@dataclass(frozen=True)
class FingerPose:
    center: tuple[float, float]
    index_angle: float
    middle_angle: float
    thumb_spread: float

    def valid(self):
        values = (*self.center, self.index_angle, self.middle_angle, self.thumb_spread)
        return (all(isfinite(v) for v in values)
                and all(0 <= v <= 1 for v in self.center)
                and 0 <= self.index_angle <= 180 and 0 <= self.middle_angle <= 180
                and self.thumb_spread >= 0)


class FingerMouse:
    """One button at a time; loss always releases, recovery requires neutral."""

    def __init__(self, bend_angle=DEFAULT_BEND_ANGLE, release_angle=DEFAULT_RELEASE_ANGLE, press_seconds=0.07,
                 release_seconds=0.05, neutral_seconds=0.20, mode_seconds=0.18,
                 smoothing_seconds=0.075, scroll_step=0.055, button_source="angles",
                 difference_press=20., difference_release=8., index_bend_angle=None,
                 middle_bend_angle=None, index_release_angle=None, middle_release_angle=None):
        index_bend_angle = bend_angle if index_bend_angle is None else index_bend_angle
        middle_bend_angle = bend_angle if middle_bend_angle is None else middle_bend_angle
        index_release_angle = release_angle if index_release_angle is None else index_release_angle
        middle_release_angle = release_angle if middle_release_angle is None else middle_release_angle
        if not (0 < bend_angle < release_angle < 180 and
                min(press_seconds, release_seconds, neutral_seconds, mode_seconds,
                    smoothing_seconds, scroll_step) > 0):
            raise ValueError("Invalid finger controller thresholds")
        if not (0 < index_bend_angle < index_release_angle < 180 and
                0 < middle_bend_angle < middle_release_angle < 180):
            raise ValueError("Each finger requires 0 < bend angle < release angle < 180")
        if button_source not in {"angles", "difference"} or not 0 <= difference_release < difference_press <= 180:
            raise ValueError("Require button source angles/difference and 0 <= difference_release < difference_press <= 180")
        self.bend_angle = bend_angle
        self.release_angle = release_angle
        self.index_bend_angle = index_bend_angle
        self.middle_bend_angle = middle_bend_angle
        self.index_release_angle = index_release_angle
        self.middle_release_angle = middle_release_angle
        self.press_seconds = press_seconds
        self.release_seconds = release_seconds
        self.neutral_seconds = neutral_seconds
        self.mode_seconds = mode_seconds
        self.smoothing_seconds = smoothing_seconds
        self.scroll_step = scroll_step
        self.button_source = button_source
        self.difference_press = difference_press
        self.difference_release = difference_release
        self._position = None
        self.reset()

    def reset(self, position=None):
        """Caller must release OS buttons before resetting an active controller."""
        if position is not None:
            self._position = tuple(max(0., min(1., v)) for v in position)
        self._pressed = None
        self._pressed_since = None
        self._candidate = None
        self._candidate_since = None
        self._neutral_since = None
        self._neutral_samples = []
        self._neutral_angles = None
        self._current_angles = None
        self._mode_candidate = None
        self._mode_since = None
        self._last_time = None
        self._anchor = None
        self._origin = self._position
        self._scroll_y = None
        self._scroll_filtered = None
        self.armed = False
        self.mode = "move"

    @property
    def status(self):
        if not self.armed:
            return "Straighten both fingers + open thumb"
        if self._mode_candidate:
            return "Switching mode"
        if self.mode == "scroll":
            return "Scroll (open thumb to return)"
        status = f"{self._pressed.title()} held" if self._pressed else "Move / bend index or middle"
        signal = self.button_signal
        if self.button_source == "difference" and signal is not None:
            status += f" | Delta {signal['corrected_difference_degrees']:+.0f} deg"
        return status

    @property
    def button_signal(self):
        if self._neutral_angles is None or self._current_angles is None:
            return None
        index, middle = self._current_angles
        neutral_index, neutral_middle = self._neutral_angles
        return {"source": self.button_source,
                "raw_difference_degrees": middle - index,
                "neutral_difference_degrees": neutral_middle - neutral_index,
                "corrected_difference_degrees": (middle - index) - (neutral_middle - neutral_index),
                "index_bend_delta_degrees": neutral_index - index,
                "middle_bend_delta_degrees": neutral_middle - middle}

    def _difference_button(self, thumb_open):
        signal = self.button_signal
        delta = signal["corrected_difference_degrees"]
        index_delta = signal["index_bend_delta_degrees"]
        middle_delta = signal["middle_bend_delta_degrees"]
        if self._pressed == "left":
            return "left" if delta > self.difference_release and index_delta > 5 else None
        if self._pressed == "right":
            return "right" if delta < -self.difference_release and middle_delta > 5 else None
        if thumb_open:
            # Extension of the other finger alone must never act as a press.
            if delta >= self.difference_press and index_delta >= 10:
                return "left"
            if delta <= -self.difference_press and middle_delta >= 10:
                return "right"
        return None

    def release(self):
        actions = [MouseAction("button_up", button=self._pressed)] if self._pressed else []
        self.reset()
        return actions

    def _reanchor(self, center):
        self._anchor = center
        if self._position is None:
            self._position = tuple(max(0., min(1., (v - ROI_MARGIN) / (1 - 2 * ROI_MARGIN)))
                                   for v in center)
        self._origin = self._position

    def _move(self, center, dt):
        target = tuple(max(0., min(1., old + (new - anchor) / (1 - 2 * ROI_MARGIN)))
                       for old, new, anchor in zip(self._origin, center, self._anchor))
        alpha = 1 - exp(-dt / self.smoothing_seconds)
        self._position = tuple(old + alpha * (new - old)
                               for old, new in zip(self._position, target))
        return MouseAction("move", position=self._position)

    def update(self, pose, now):
        if not isfinite(now) or (self._last_time is not None and now < self._last_time):
            raise ValueError("Frame times must be finite and monotonic")
        # A stalled capture/inference is a discontinuity, never a confirmed press.
        if self._last_time is not None and now - self._last_time > 0.35:
            actions = self.release()
            self._last_time = now
            return actions
        dt = min(0.1, now - self._last_time) if self._last_time is not None else 0.
        self._last_time = now
        if pose is None or not pose.valid():
            return self.release()
        self._current_angles = (pose.index_angle, pose.middle_angle)
        straight = (pose.index_angle >= self.index_release_angle
                    and pose.middle_angle >= self.middle_release_angle)
        thumb_open = pose.thumb_spread >= 0.75
        thumb_closed = pose.thumb_spread <= 0.45
        if not self.armed:
            if not (straight and thumb_open):
                self._neutral_since = None
                self._neutral_samples = []
                return []
            self._neutral_samples.append(self._current_angles)
            if self._neutral_since is None:
                self._neutral_since = now
            if now - self._neutral_since + 1e-9 < self.neutral_seconds:
                return []
            self.armed = True
            self._neutral_angles = tuple(median(values) for values in zip(*self._neutral_samples))
            self._neutral_samples = []
            self._reanchor(pose.center)
            return [MouseAction("move", position=self._position)]

        # Mode changes are only possible with both fingers released and straight.
        requested = ("scroll" if self.mode == "move" and thumb_closed else
                     "move" if self.mode == "scroll" and thumb_open else None)
        if straight and self._pressed is None and requested:
            self._candidate = self._candidate_since = None
            if self._mode_candidate != requested:
                self._mode_candidate, self._mode_since = requested, now
            if now - self._mode_since + 1e-9 >= self.mode_seconds:
                self.mode = requested
                self._mode_candidate = self._mode_since = None
                self._scroll_y = self._scroll_filtered = pose.center[1]
                self._reanchor(pose.center)
            return []
        self._mode_candidate = self._mode_since = None

        if self.mode == "scroll":
            if not straight or not thumb_closed:
                self._scroll_y = self._scroll_filtered = None
                return []
            if self._scroll_y is None:
                self._scroll_y = self._scroll_filtered = pose.center[1]
            alpha = 1 - exp(-dt / self.smoothing_seconds)
            self._scroll_filtered += alpha * (pose.center[1] - self._scroll_filtered)
            steps = max(-3, min(3, trunc((self._scroll_y - self._scroll_filtered)
                                        / ((1 - 2 * ROI_MARGIN) * self.scroll_step))))
            if steps:
                self._scroll_y -= steps * (1 - 2 * ROI_MARGIN) * self.scroll_step
                return [MouseAction("scroll", steps=steps)]
            return []

        index_bent = pose.index_angle <= self.index_bend_angle
        middle_bent = pose.middle_angle <= self.middle_bend_angle
        if index_bent and middle_bent:
            return self.release()
        if self.button_source == "difference":
            desired = self._difference_button(thumb_open)
        elif self._pressed:
            angle = pose.index_angle if self._pressed == "left" else pose.middle_angle
            release_angle = self.index_release_angle if self._pressed == "left" else self.middle_release_angle
            other_bent = middle_bent if self._pressed == "left" else index_bent
            if other_bent:
                return self.release()
            desired = None if angle >= release_angle else self._pressed
        else:
            desired = ("left" if index_bent and pose.middle_angle >= self.middle_release_angle else
                       "right" if middle_bent and pose.index_angle >= self.index_release_angle else None)
            if not thumb_open:
                desired = None
        if desired != self._candidate:
            self._candidate, self._candidate_since = desired, now
        edges = []
        if desired != self._pressed:
            delay = self.press_seconds if desired else self.release_seconds
            if self._candidate_since is not None and now - self._candidate_since + 1e-9 >= delay:
                if self._pressed:
                    edges.append(MouseAction("button_up", button=self._pressed))
                if desired:
                    edges.append(MouseAction("button_down", button=desired))
                    self._pressed_since = now
                self._pressed = desired
        # Absorb the small palm displacement while bending; then allow dragging.
        settling = desired is not None and (self._pressed is None or
                    (self._pressed_since is not None and now - self._pressed_since < 0.08))
        if settling:
            self._reanchor(pose.center)
            return edges
        return [self._move(pose.center, dt), *edges]
