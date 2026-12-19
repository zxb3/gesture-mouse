"""Finger-state mouse control: MediaPipe landmarks + classical ML classifier + FingerMouse state machine."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "client"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np

from demo import release_buttons, send_action
from finger_control import FingerMouse, FingerPose
from finger_ml_features import CLASSES, TemporalFeatureBuffer, finger_angles_deg
from hand_landmarks import pose_from_landmarks
from preview_camera import LatestCamera

EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
TEXT = {"neutral": "NEUTRAL", "left_click": "INDEX ONLY", "right_click": "MIDDLE ONLY", "other": "BOTH FINGERS"}
COLORS = {"neutral": (50, 230, 50), "left_click": (0, 140, 255), "right_click": (255, 120, 0), "other": (0, 0, 255)}
# Synthetic angles fed to the unchanged FingerMouse state machine (bend <= 120, straight >= 150).
STATE_ANGLES = {"neutral": (175.0, 175.0), "left_click": (100.0, 175.0),
                "right_click": (175.0, 100.0), "other": (100.0, 100.0)}


def make_controller(args):
    return FingerMouse(bend_angle=120, release_angle=150, press_seconds=args.press_ms / 1000,
                       release_seconds=.05, neutral_seconds=.20, mode_seconds=.18,
                       smoothing_seconds=.075, scroll_step=.055, button_source="angles",
                       index_bend_angle=120, index_release_angle=150,
                       middle_bend_angle=120, middle_release_angle=150)


def build_detector(task_path):
    import mediapipe as mp
    return mp, mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5))


def classify(hand, width, height, classifier, buffer, prob_history):
    vector = buffer.push(hand, width, height)
    prob_history.append(classifier.predict_proba(vector[None])[0])
    smooth = np.mean(prob_history, axis=0)
    index = int(np.argmax(smooth))
    return CLASSES[index], float(smooth[index]), smooth


def main(args):
    bundle = joblib.load(args.model)
    classifier, classes = bundle["classifier"], bundle["classes"]
    if classes != CLASSES:
        raise ValueError("Classifier class order differs from CLASSES")
    if hasattr(classifier, "n_jobs"):
        classifier.n_jobs = 1
    import mediapipe as mp
    task = build_detector(args.task)[1]
    args.output.mkdir(parents=True, exist_ok=False)
    buffer = TemporalFeatureBuffer()
    prob_history = deque(maxlen=args.smooth_frames)
    controller = make_controller(args)
    counts, actions_count, executed_count = Counter(), Counter(), Counter()
    angle_rows = []

    if args.video is not None:
        stream = None
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise OSError(f"Could not open {args.video}")
        mouse, screen, enabled = None, None, False
        window_open = False
    else:
        capture = None
        mouse, screen, enabled = None, None, False
        if args.mouse:
            import pyautogui as mouse
            screen = mouse.size()
            mouse.FAILSAFE = True
        window_open = True

    title = "ML finger mouse | Space toggles control"
    held = set()
    frames = 0
    started = perf_counter()
    prior_ms = -1

    def release_held():
        if mouse is not None and held:
            release_buttons(mouse, held)
            held.clear()

    def next_frame():
        nonlocal prior_ms
        if capture is not None:
            ok, image = capture.read()
            if not ok:
                return None
            now = frames / 30.0
            return image, now
        sample = camera.read()
        now = sample.captured_at - started
        return sample.image, now

    camera = None
    if capture is None:
        camera = LatestCamera(args.camera, cv2.CAP_DSHOW)

    with (args.output / "events.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        try:
            while True:
                item = next_frame()
                if item is None:
                    break
                raw, now = item
                timestamp_ms = max(prior_ms + 1, int(round(now * 1000)))
                prior_ms = timestamp_ms
                height, width = raw.shape[:2]
                rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                result = task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
                hand = None
                label, confidence, smooth = None, 0.0, None
                if result.hand_landmarks:
                    hand = np.asarray([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], np.float32)
                    label, confidence, smooth = classify(hand, width, height, classifier, buffer, prob_history)
                else:
                    buffer.push(None, width, height)
                    prob_history.clear()
                pose_for_controller, real = None, None
                angles = None
                if hand is not None:
                    try:
                        real = pose_from_landmarks(hand.tolist(), width, height)
                        angles = finger_angles_deg(hand, width, height)
                        index_angle, middle_angle = STATE_ANGLES[label]
                        # The classifier already decided the finger state, so keep the thumb from
                        # vetoing a click; only preserve a closed thumb in neutral for scroll entry.
                        thumb = real.thumb_spread
                        if not (label == "neutral" and thumb <= 0.45):
                            thumb = max(thumb, 0.80)
                        # Camera frames are unflipped for inference but displayed mirrored, so mirror the cursor center.
                        center = (1.0 - float(real.center[0]), float(real.center[1]))
                        pose_for_controller = FingerPose(center, index_angle, middle_angle, thumb)
                        angle_rows.append(angles)
                    except ValueError:
                        hand = None
                frame_actions = controller.update(pose_for_controller, now)
                frame_executed = []
                for action in frame_actions:
                    actions_count[action.kind] += 1
                    if not enabled or mouse is None:
                        continue
                    try:
                        if action.kind == "button_down":
                            held.add(action.button)
                        send_action(mouse, action, screen)
                        if action.kind == "button_up":
                            held.discard(action.button)
                        executed_count[action.kind] += 1
                        frame_executed.append(asdict(action))
                    except mouse.FailSafeException:
                        enabled = False
                        release_held()
                        controller.reset()
                label_name = label or "no_hand"
                counts[label_name] += 1
                frames += 1
                stream.write(json.dumps({
                    "frame": frames, "seconds": round(now, 4), "hand_count": int(hand is not None),
                    "ml_state": label_name, "confidence": round(float(confidence), 4),
                    "probabilities": None if smooth is None else [round(float(v), 4) for v in smooth],
                    "angles_deg": None if angles is None else [round(float(v), 1) for v in angles],
                    "controller_status": controller.status, "mouse_enabled": bool(enabled),
                    "suggested_actions": [asdict(x) for x in frame_actions], "executed_actions": frame_executed,
                    "system_input_sent": bool(frame_executed),
                }) + "\n")
                canvas = cv2.flip(raw, 1)
                if hand is not None:
                    points = [(int(round((1.0 - float(p[0])) * width)), int(round(float(p[1]) * height))) for p in hand]
                    color = COLORS[label]
                    for a, b in EDGES:
                        cv2.line(canvas, points[a], points[b], color, 2, cv2.LINE_AA)
                    for point in points:
                        cv2.circle(canvas, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
                if window_open:
                    atxt = (f"index PIP {angles[0]:.0f} deg | middle PIP {angles[1]:.0f} deg"
                            if angles is not None else "no hand")
                    state_txt = (f"{TEXT[label]} {confidence:.2f}" if label is not None else "NO HAND")
                    mode = ("MOUSE ACTIVE" if enabled else
                            ("MOUSE DISABLED" if mouse is None else "PREVIEW | SPACE TO ENABLE MOUSE"))
                    lines = [(f"ML FINGER MOUSE | {mode}", (0, 245, 245)),
                             (f"{state_txt} | {atxt}", (0, 245, 245)),
                             (controller.status, (255, 255, 255)),
                             ("Straight + open thumb to arm | index=left | middle=right | thumb closed=scroll",
                              (255, 255, 255)),
                             ("Move cursor to top-left for emergency stop", (255, 255, 255))]
                    for y, (text, color) in zip((25, 53, 80, 107, 134), lines):
                        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .50, color, 2, cv2.LINE_AA)
                    cv2.imshow(title, canvas)
                    key = cv2.waitKey(1) & 255
                    if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key == ord(" ") and mouse is not None:
                        release_held()
                        enabled = not enabled
                        if enabled:
                            px, py = mouse.position()
                            controller.reset(position=((px - 8) / (screen[0] - 17), (py - 8) / (screen[1] - 17)))
                        else:
                            controller.reset()
        finally:
            try:
                release_held()
            finally:
                if camera is not None:
                    camera.close()
                if capture is not None:
                    capture.release()
                task.close()
                if window_open:
                    cv2.destroyAllWindows()

    summary = {"frames": frames, "elapsed_seconds": round(perf_counter() - started, 2),
               "prediction_counts": dict(counts),
               "mean_angles_deg": np.mean(angle_rows, axis=0).tolist() if angle_rows else None,
               "suggested_actions": dict(actions_count), "executed_actions": dict(executed_count),
               "model": str(args.model), "smooth_frames": args.smooth_frames, "press_ms": args.press_ms,
               "source": str(args.video) if args.video is not None else f"camera:{args.camera}",
               "system_input_sent": bool(executed_count)}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/finger_ml_mediapipe/model.joblib"))
    parser.add_argument("--task", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mouse", action="store_true", help="Enable mouse control with Space")
    parser.add_argument("--video", type=Path, help="Replay a recorded video headlessly (no mouse)")
    parser.add_argument("--smooth-frames", type=int, default=4)
    parser.add_argument("--press-ms", type=float, default=60)
    main(parser.parse_args())
