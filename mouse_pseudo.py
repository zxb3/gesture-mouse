"""Temporal click proposals from teacher landmarks; never operating-system input."""
from dataclasses import asdict, dataclass
import math

import numpy as np

LABELS = ("neutral", "left_click", "right_click", "other")
RULE_VERSION = "index-or-two-finger-cycle-v1"


@dataclass(frozen=True)
class ClickRules:
    bend: float = 110.
    release: float = 150.
    neutral_seconds: float = .12
    minimum_bend_seconds: float = .06
    sync_seconds: float = .15
    maximum_cycle_seconds: float = 2.
    maximum_gap_seconds: float = .25

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Rules must be finite")
        if not 0 < self.bend < self.release < 180 or min(list(values.values())[2:]) <= 0:
            raise ValueError("Invalid angle or timing thresholds")


def hand_angles(points, width, height):
    """Return PIP angles and wrist; no handedness score is treated as joint quality."""
    points = np.asarray(points, np.float32)
    if points.shape != (21, 3) or not np.isfinite(points).all() or min(width, height) <= 0:
        return None
    inside = ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(axis=1)
    if inside.sum() < 19 or not inside[[0, 5, 6, 7, 9, 10, 11, 17]].all():
        return None
    metric = points * [width, height, width]
    scale = max(np.linalg.norm(metric[9] - metric[0]), np.linalg.norm(metric[17] - metric[5]))
    if scale < 8:
        return None
    angles = []
    for a, b, c in ((5, 6, 7), (9, 10, 11)):
        u, v = metric[a] - metric[b], metric[c] - metric[b]
        divisor = np.linalg.norm(u) * np.linalg.norm(v)
        if divisor < 1e-6:
            return None
        angles.append(float(np.degrees(np.arccos(np.clip(np.dot(u, v) / divisor, -1, 1)))))
    return {"index": angles[0], "middle": angles[1], "wrist": metric[0].tolist(), "scale": float(scale)}


class ClickTeacher:
    """Propose a click only after a complete cycle; a right click cannot emit a left prefix.

    Proposals are weak labels, require manual review, and make no button-down/up calls.
    Middle-first/right-click synchrony is explicitly checked. Missing hands abort a cycle.
    """
    def __init__(self, rules=None):
        self.rules = rules or ClickRules()
        self.last_time = None
        self.clear()

    def clear(self):
        self.armed = False
        self.neutral_since = None
        self.active = None
        self.bent = [False, False]
        self.last_pose = None

    def update(self, seconds, pose):
        if not math.isfinite(seconds) or (self.last_time is not None and seconds <= self.last_time):
            raise ValueError("Teacher timestamps must increase strictly")
        gap = self.last_time is not None and seconds - self.last_time > self.rules.maximum_gap_seconds
        self.last_time = seconds
        reason = None
        if pose is not None and self.last_pose is not None:
            displacement = np.linalg.norm(np.asarray(pose["wrist"]) - self.last_pose["wrist"])
            if displacement > 2 * max(pose["scale"], self.last_pose["scale"]):
                reason = "wrist_jump"
        if pose is None or gap or reason:
            event = self._abort(seconds, reason or ("timestamp_gap" if gap else "missing_or_ambiguous_hand"))
            self.clear()
            return "unknown", event
        self.last_pose = pose
        angles = (pose["index"], pose["middle"])
        straight = all(angle >= self.rules.release for angle in angles)
        for finger, angle in enumerate(angles):
            if angle <= self.rules.bend:
                self.bent[finger] = True
            elif angle >= self.rules.release:
                self.bent[finger] = False
        if not self.armed:
            self.neutral_since = (self.neutral_since if self.neutral_since is not None else seconds) if straight else None
            if self.neutral_since is not None and seconds - self.neutral_since >= self.rules.neutral_seconds:
                self.armed = True
            return "neutral" if straight else "transition", None
        if self.active is None and any(self.bent):
            self.active = {"start": seconds, "first": [None, None], "last": [None, None]}
        if self.active is not None:
            for finger, bent in enumerate(self.bent):
                if bent:
                    if self.active["first"][finger] is None:
                        self.active["first"][finger] = seconds
                    self.active["last"][finger] = seconds
            if seconds - self.active["start"] > self.rules.maximum_cycle_seconds:
                event = self._abort(seconds, "long_hold")
                self.clear()
                return "transition", event
            if straight:
                active = self.active
                durations = [last - first if first is not None else 0.
                             for first, last in zip(active["first"], active["last"])]
                first = active["first"]
                valid = [first[i] is not None and durations[i] + 1e-8 >= self.rules.minimum_bend_seconds for i in range(2)]
                if valid == [True, False] and first[1] is None:
                    label, reason = "left_click", "index_cycle"
                elif all(valid) and abs(first[0] - first[1]) <= self.rules.sync_seconds + 1e-8:
                    label, reason = "right_click", "two_finger_cycle"
                else:
                    label, reason = "unlabeled", "short_or_asynchronous_cycle"
                event = {"start_seconds": active["start"], "end_seconds": seconds,
                         "suggested_label": label, "reason": reason}
                self.clear()
                self.neutral_since = seconds
                self.last_pose = pose
                return "neutral", event
        return ("both_down" if all(self.bent) else "index_down" if self.bent[0] else
                "middle_down" if self.bent[1] else "neutral" if straight else "transition"), None

    def _abort(self, seconds, reason):
        if self.active is None:
            return None
        return {"start_seconds": self.active["start"], "end_seconds": seconds,
                "suggested_label": "unlabeled", "reason": reason}

    def finish(self):
        event = self._abort(self.last_time, "incomplete_at_end") if self.last_time is not None else None
        self.clear()
        return event


def causal_indices(timestamps, end, count=16, interval=.1):
    """Fixed wall-clock sampling; left pad with first frame, never read future frames."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if not len(timestamps) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Invalid source timestamps")
    if count < 1 or interval <= 0 or not math.isfinite(end):
        raise ValueError("Invalid sampling settings")
    grid = end - np.arange(count - 1, -1, -1) * interval
    return np.maximum(0, np.searchsorted(timestamps, grid + 1e-8, side="right") - 1)
