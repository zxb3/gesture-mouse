from dataclasses import dataclass
from math import hypot, trunc


CLASSES = ("one", "ok", "peace", "palm", "no_gesture")
REQUIRED_GESTURES = frozenset(CLASSES[:4])
ROI_MARGIN = 0.16


@dataclass(frozen=True)
class Detection:
    gesture: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass(frozen=True)
class MouseAction:
    kind: str
    position: tuple[float, float] | None = None
    steps: int = 0
    button: str = "left"


class HandTracker:
    """Follow one hand so a second person cannot immediately take over."""

    def __init__(self, radius=0.24, missing_limit=4):
        self.radius = radius
        self.missing_limit = missing_limit
        self.center = None
        self.missing = 0

    def update(self, detections):
        if self.center is None:
            selected = max(detections, key=lambda d: d.confidence, default=None)
        else:
            def distance(detection):
                x, y = detection.center
                return hypot(x - self.center[0], y - self.center[1])

            selected = min(detections, key=distance, default=None)
            if selected is not None and distance(selected) > self.radius:
                selected = None

        if selected is not None:
            self.center = selected.center
            self.missing = 0
        else:
            self.missing += 1
            if self.missing >= self.missing_limit:
                self.center = None
        return selected


class GestureMouse:
    """Translate an observed gesture into actions without touching the OS."""

    def __init__(self, stable_frames=3, click_frames=5, smoothing=0.33, scroll_step=0.055):
        if not 1 <= stable_frames <= click_frames or not 0 < smoothing <= 1 or scroll_step <= 0:
            raise ValueError("Invalid gesture confirmation, smoothing or scroll settings")
        self.stable_frames = stable_frames
        self.click_frames = click_frames
        self.smoothing = smoothing
        self.scroll_step = scroll_step
        self.reset()

    def reset(self):
        self._candidate = None
        self._count = 0
        self._position = None
        self._scroll_y = None
        self._click_armed = False

    def update(self, detection):
        gesture = detection.gesture if detection is not None else None
        if gesture != self._candidate:
            self._candidate = gesture
            self._count = 0
            self._position = None
            self._scroll_y = None
        self._count += 1
        if gesture not in {"one", "ok"}:
            self._click_armed = False

        if gesture == "ok":
            if self._count >= self.click_frames and self._click_armed:
                self._click_armed = False
                return MouseAction("click")
            return None
        if gesture not in {"one", "peace"} or self._count < self.stable_frames:
            return None

        target = tuple(
            max(0.0, min(1.0, (value - ROI_MARGIN) / (1 - 2 * ROI_MARGIN)))
            for value in detection.center
        )
        if self._position is None:
            self._position = target
        else:
            self._position = tuple(
                old + self.smoothing * (new - old) for old, new in zip(self._position, target)
            )

        if gesture == "one":
            self._click_armed = True
            return MouseAction("move", position=self._position)

        y = self._position[1]
        if self._scroll_y is None:
            self._scroll_y = y
        steps = trunc((self._scroll_y - y) / self.scroll_step)
        if steps:
            self._scroll_y -= steps * self.scroll_step
            return MouseAction("scroll", steps=max(-3, min(3, steps)))
        return None
