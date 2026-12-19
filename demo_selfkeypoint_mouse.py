"""Self-trained hand keypoint model driven mouse: keypoints -> 2D features -> classical classifier -> FingerMouse."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "client"))

import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch

from demo import release_buttons, send_action
from finger_control import FingerMouse, FingerPose
from finger_ml_features import CLASSES, FingerStateTCN, TemporalFeatureBuffer, frame_features
from hand_landmarks import pose_from_landmarks
from preview_camera import LatestCamera
from preview_hand_keypoints import load_model, predict_refined

EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
TEXT = {"neutral": "NEUTRAL", "left_click": "INDEX ONLY", "right_click": "FIST", "other": "TWO-FINGER BEND"}
COLORS = {"neutral": (50, 230, 50), "left_click": (0, 140, 255), "right_click": (255, 120, 0), "other": (0, 0, 255)}
STATE_ANGLES = {"neutral": (175.0, 175.0), "left_click": (100.0, 175.0),
                "right_click": (175.0, 100.0), "other": (100.0, 100.0)}


def make_controller(args):
    return FingerMouse(bend_angle=120, release_angle=150, press_seconds=args.press_ms / 1000,
                       release_seconds=args.release_ms / 1000, neutral_seconds=.20, mode_seconds=.18,
                       smoothing_seconds=.075, scroll_step=.055, button_source="angles",
                       index_bend_angle=120, index_release_angle=150,
                       middle_bend_angle=120, middle_release_angle=150)


def main(args):
    keypoint_model = load_model(args.weights)
    keypoint_model.presence_threshold = args.presence_threshold
    bundle = joblib.load(args.classifier)
    sequence_mode = bundle.get("kind") == "tcn_sequence"
    classes = bundle["classes"]
    if classes != CLASSES:
        raise ValueError("Classifier class order differs from CLASSES")
    if sequence_mode:
        classifier = FingerStateTCN.build(bundle["feature_dim"], bundle["hidden"], len(classes))
        classifier.load_state_dict(bundle["state_dict"])
        classifier.eval()
        seq_window = int(bundle["window"])
        seq_buffer = deque(maxlen=seq_window)
        seq_mean, seq_std = bundle["mean"], bundle["std"]
    else:
        classifier = bundle["classifier"]
        if hasattr(classifier, "n_jobs"):
            classifier.n_jobs = 1
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    buffer = TemporalFeatureBuffer()
    prob_history = deque(maxlen=args.smooth_frames)
    controller = make_controller(args)
    counts, actions_count, executed_count = Counter(), Counter(), Counter()
    smoothed_xy, presence = None, 0.0
    sticky_state = None
    frames = 0
    started = perf_counter()
    prior_ms = -1
    held = set()
    mouse = screen = None
    enabled = False

    if args.video is not None:
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise OSError(f"Could not open {args.video}")
        camera = None
        window_open = False
    else:
        capture = None
        camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
        window_open = True
        if args.mouse:
            import pyautogui as mouse
            screen = mouse.size()
            mouse.FAILSAFE = True

    title = "Self-trained keypoint mouse | Space toggles control"

    def release_held():
        if mouse is not None and held:
            release_buttons(mouse, held)
            held.clear()

    def next_frame():
        if capture is not None:
            ok, image = capture.read()
            if not ok:
                return None
            return image, frames / 30.0
        sample = camera.read()
        return sample.image, sample.captured_at - started

    with (args.output / "events.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        try:
            while True:
                item = next_frame()
                if item is None:
                    break
                raw, now = item
                height, width = raw.shape[:2]
                xy_px, presence = predict_refined(keypoint_model, raw, args.refine_factor)
                label, confidence, smooth_probs = None, 0.0, None
                raw_label = None
                angles = None
                pose_for_controller = None
                hand_points = None
                if xy_px is not None:
                    if smoothed_xy is None or smoothed_xy.shape != xy_px.shape:
                        smoothed_xy = xy_px.copy()
                    else:
                        speed = float(np.linalg.norm(xy_px - smoothed_xy, axis=-1).mean())
                        alpha = min(0.9, args.smooth_alpha
                                    + args.smooth_speed_gain * min(1.0, speed / args.fast_pixels))
                        smoothed_xy = alpha * xy_px + (1 - alpha) * smoothed_xy
                    hand = np.concatenate([smoothed_xy / np.array([width, height], np.float32),
                                           np.zeros((21, 1), np.float32)], axis=1).astype(np.float32)
                    if sequence_mode:
                        seq_buffer.append(frame_features(hand, width, height))
                        sequence = list(seq_buffer)
                        if len(sequence) < seq_window:
                            sequence = [sequence[0]] * (seq_window - len(sequence)) + sequence
                        batch = (np.stack(sequence) - seq_mean) / seq_std
                        with torch.inference_mode():
                            logits = classifier(torch.from_numpy(batch[None].astype(np.float32)))
                            prob_history.append(torch.softmax(logits, dim=-1)[0].numpy().astype(np.float32))
                    else:
                        vector = buffer.push(hand, width, height)
                        prob_history.append(classifier.predict_proba(vector[None])[0])
                    smooth_probs = np.mean(prob_history, axis=0)
                    state_index = int(np.argmax(smooth_probs))
                    if sticky_state is not None:
                        sticky_index = CLASSES.index(sticky_state)
                        if (smooth_probs[sticky_index] >= args.hold_probability
                                and smooth_probs[sticky_index] >= smooth_probs[state_index] - args.switch_margin):
                            state_index = sticky_index
                    confidence = float(smooth_probs[state_index])
                    raw_label = classes[int(np.argmax(smooth_probs))]
                    label = classes[state_index] if confidence >= args.min_confidence else "neutral"
                    if label != "neutral":
                        sticky_state = label
                    elif sticky_state is not None and smooth_probs[CLASSES.index(sticky_state)] < args.hold_probability:
                        sticky_state = None
                    try:
                        real = pose_from_landmarks(hand.tolist(), width, height)
                        index_angle, middle_angle = STATE_ANGLES[label]
                        thumb = real.thumb_spread
                        if not (label == "neutral" and thumb <= 0.45):
                            thumb = max(thumb, 0.80)
                        # Camera frames are unflipped for inference but displayed mirrored, so mirror the cursor center.
                        center = (1.0 - float(real.center[0]), float(real.center[1]))
                        pose_for_controller = FingerPose(center, index_angle, middle_angle, thumb)
                        angles = (real.index_angle, real.middle_angle)
                        hand_points = smoothed_xy
                    except ValueError:
                        label = None
                        pose_for_controller = None
                else:
                    smoothed_xy = None
                    if sequence_mode:
                        seq_buffer.clear()
                    else:
                        buffer.push(None, width, height)
                    prob_history.clear()
                    sticky_state = None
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
                counts[label or "no_hand"] += 1
                frames += 1
                stream.write(json.dumps({
                    "frame": frames, "seconds": round(float(now), 4), "hand_found": bool(hand_points is not None),
                    "presence": round(float(presence), 3), "state": label or "no_hand",
                    "raw_state": raw_label or "no_hand", "confidence": round(float(confidence), 4),
                    "probabilities": None if smooth_probs is None else [round(float(v), 4) for v in smooth_probs],
                    "smoothed_angles_deg": None if angles is None else [round(float(v), 1) for v in angles],
                    "controller_status": controller.status, "mouse_enabled": bool(enabled),
                    "suggested_actions": [asdict(x) for x in frame_actions], "executed_actions": frame_executed,
                    "system_input_sent": bool(frame_executed),
                }) + "\n")
                canvas = cv2.flip(raw, 1)
                if hand_points is not None and label is not None:
                    points = [(int(round(float(width - x))), int(round(float(y)))) for x, y in hand_points]
                    color = COLORS[label]
                    for a, b in EDGES:
                        cv2.line(canvas, points[a], points[b], color, 2, cv2.LINE_AA)
                    for point in points:
                        cv2.circle(canvas, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
                if window_open:
                    fps = frames / max(perf_counter() - started, 1e-6)
                    mode = ("MOUSE ACTIVE" if enabled else
                            ("MOUSE DISABLED" if mouse is None else "PREVIEW | SPACE TO ENABLE MOUSE"))
                    state_txt = f"{TEXT[label]} {confidence:.2f}" if label is not None else "NO HAND"
                    lines = [(f"SELF KEYPOINT + ML | {mode} | {fps:.1f} FPS", (0, 245, 245)),
                             (f"{state_txt} | presence {presence:.3f}", (0, 245, 245)),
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
                if window_open:
                    cv2.destroyAllWindows()

    summary = {"frames": frames, "elapsed_seconds": round(perf_counter() - started, 2),
               "prediction_counts": dict(counts),
               "suggested_actions": dict(actions_count), "executed_actions": dict(executed_count),
               "keypoint_weights": str(args.weights), "classifier": str(args.classifier),
               "refine_factor": args.refine_factor, "smooth_alpha": args.smooth_alpha,
               "presence_threshold": args.presence_threshold, "smooth_frames": args.smooth_frames,
               "press_ms": args.press_ms,
               "source": str(args.video) if args.video is not None else f"camera:{args.camera}",
               "system_input_sent": bool(executed_count)}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/hand_keypoint_gesture/presence_xl.pt"))
    parser.add_argument("--classifier", type=Path, default=Path("models/hand_keypoint_gesture/seq_model.joblib"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mouse", action="store_true", help="Enable mouse control with Space")
    parser.add_argument("--video", type=Path, help="Replay a recorded video headlessly (no mouse)")
    parser.add_argument("--refine-factor", type=float, default=2.2)
    parser.add_argument("--smooth-alpha", type=float, default=0.4)
    parser.add_argument("--smooth-speed-gain", type=float, default=0.5)
    parser.add_argument("--fast-pixels", type=float, default=30.0)
    parser.add_argument("--presence-threshold", type=float, default=0.999)
    parser.add_argument("--smooth-frames", type=int, default=3)
    parser.add_argument("--press-ms", type=float, default=120)
    parser.add_argument("--release-ms", type=float, default=150)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=0.45,
        help="Low-confidence states are treated as neutral (no click)")
    parser.add_argument("--hold-probability", type=float, default=0.30,
        help="Keep an active click state while its smoothed probability stays above this")
    parser.add_argument("--switch-margin", type=float, default=0.15,
        help="Switch away from an active click state only when the new state leads by this margin")
    main(parser.parse_args())
