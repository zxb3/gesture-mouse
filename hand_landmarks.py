"""MediaPipe Tasks adapter, matched to the hand selected by the YOLO tracker."""
from math import acos, degrees, dist, isfinite
from pathlib import Path

from finger_control import FingerPose


def joint_angle(a, b, c):
    u = tuple(x - y for x, y in zip(a, b))
    v = tuple(x - y for x, y in zip(c, b))
    lengths = dist(a, b) * dist(c, b)
    if lengths < 1e-10:
        raise ValueError("Degenerate finger joint")
    return degrees(acos(max(-1., min(1., sum(x * y for x, y in zip(u, v)) / lengths))))


def pose_from_landmarks(points, width, height, world=None):
    if len(points) != 21 or not all(isfinite(v) for p in points for v in p):
        raise ValueError("Expected 21 finite hand landmarks")
    metric = world if world is not None else [(x * width, y * height, z * width) for x, y, z in points]
    if len(metric) != 21 or not all(isfinite(v) for p in metric for v in p):
        raise ValueError("Invalid 3D hand landmarks")
    def finger(base):
        # PIP uses longer segments; short DIP segments can look bent on an open palm.
        return joint_angle(*metric[base:base + 3])
    palm_width = dist(metric[5], metric[17])
    if palm_width < 1e-8:
        raise ValueError("Degenerate palm")
    center = tuple(sum(points[i][axis] for i in (0, 5, 9, 13, 17)) / 5 for axis in (0, 1))
    return FingerPose(center, finger(5), finger(9), dist(metric[4], metric[5]) / palm_width)


class HandLandmarks:
    def __init__(self, model_path):
        import mediapipe as mp
        self.mp = mp
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Missing hand landmarks model: {model_path}. Run setup_client.py again.")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(model_path).resolve())),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6)
        self.task = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.timestamp = -1
        self.points = []

    def detect(self, frame, detection, seconds):
        import cv2
        self.points = []
        if detection is None:
            return None
        self.timestamp = max(self.timestamp + 1, round(seconds * 1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.task.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb),
                                            self.timestamp)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = detection.box
        candidates = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = [(p.x, p.y, p.z) for p in landmarks]
            world = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[index]]
            try:
                pose = pose_from_landmarks(points, w, h, world)
            except ValueError:
                continue
            x, y = pose.center
            if pose.valid() and x1 - .04 <= x <= x2 + .04 and y1 - .04 <= y <= y2 + .04:
                candidates.append((dist(pose.center, detection.center), pose, points))
        if not candidates:
            return None
        _, pose, self.points = min(candidates, key=lambda item: item[0])
        return pose

    def close(self):
        self.task.close()
