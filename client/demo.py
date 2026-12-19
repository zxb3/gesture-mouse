import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2

from control import CLASSES, Detection, GestureMouse, HandTracker, MouseAction, REQUIRED_GESTURES, ROI_MARGIN
from client_paths import models_dir
from finger_control import DEFAULT_BEND_ANGLE, DEFAULT_RELEASE_ANGLE, FingerMouse
from hand_landmarks import HandLandmarks


LABELS = {"one": "Move", "ok": "Left click", "peace": "Scroll", "palm": "Pause", "no_gesture": "Idle"}


def predict(model, frame, args):
    height, width = frame.shape[:2]
    result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
    detections = []
    for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist():
        gesture = result.names[int(class_id)]
        detections.append(Detection(
            gesture if gesture in CLASSES else "no_gesture", confidence,
            (x1 / width, y1 / height, x2 / width, y2 / height),
        ))
    return detections


def send_action(mouse, action, screen):
    if action.kind == "move":
        width, height = screen
        x, y = action.position
        mouse.moveTo(round(8 + x * (width - 17)), round(8 + y * (height - 17)), _pause=False)
    elif action.kind == "click":
        mouse.click(_pause=False)
    elif action.kind == "scroll":
        mouse.scroll(action.steps, _pause=False)
    elif action.kind == "button_down":
        mouse.mouseDown(button=action.button, _pause=False)
    elif action.kind == "button_up":
        mouse.mouseUp(button=action.button, _pause=False)


def release_buttons(mouse, held):
    """A corner fail-safe must not prevent releasing a button already held."""
    if mouse is None or not held:
        return []
    previous = mouse.FAILSAFE
    released, errors = [], []
    try:
        mouse.FAILSAFE = False
        for button in tuple(held):
            try:
                mouse.mouseUp(button=button, _pause=False)
            except Exception as error:
                errors.append(error)
            else:
                held.discard(button)
                released.append(button)
    finally:
        mouse.FAILSAFE = previous
    if errors:
        raise errors[0]
    return released


def draw(frame, detection, enabled, mouse_available, fps, latest, pose=None, points=(), status=None):
    h, w = frame.shape[:2]
    x, y = round(w * ROI_MARGIN), round(h * ROI_MARGIN)
    cv2.rectangle(frame, (x, y), (w - x, h - y), (160, 160, 160), 1)
    if detection:
        x1, y1, x2, y2 = [round(value * size) for value, size in zip(detection.box, (w, h, w, h))]
        color = (78, 232, 149) if detection.gesture in {"one", "ok", "peace"} else (85, 197, 252)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{'Hand' if status else LABELS[detection.gesture]}  {detection.confidence:.2f}"
        cv2.putText(frame, text, (x1, max(104 if status else 74, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (w, 58), (26, 28, 32), -1)
    mode = "Mouse active" if enabled else "Preview"
    cv2.putText(frame, f"{mode}  |  {fps:.1f} FPS", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                (235, 241, 246), 1, cv2.LINE_AA)
    shortcut = "Space: toggle mouse  |  Esc: quit" if mouse_available else "Esc: quit"
    cv2.putText(frame, shortcut, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (186, 198, 209), 1, cv2.LINE_AA)
    if latest:
        cv2.putText(frame, latest, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (85, 235, 252), 2, cv2.LINE_AA)
    if status:
        cv2.putText(frame, status, (12, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (85, 235, 252), 1, cv2.LINE_AA)
    if pose:
        for point in points:
            cv2.circle(frame, (round(point[0] * w), round(point[1] * h)), 3, (78, 232, 149), -1)
        cv2.circle(frame, (round(pose.center[0] * w), round(pose.center[1] * h)), 6, (255, 170, 60), 2)
        cv2.putText(frame, f"Index {pose.index_angle:.0f}  Middle {pose.middle_angle:.0f}  Thumb {pose.thumb_spread:.2f}",
                    (12, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 241, 246), 1, cv2.LINE_AA)


def run(model, args):
    mouse = None
    screen = None
    if args.mouse:
        import pyautogui

        mouse = pyautogui
        screen = mouse.size()

    backends = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    if args.stream:
        capture = cv2.VideoCapture(args.stream, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
        ])
    elif args.video:
        capture = cv2.VideoCapture(str(args.video))
    else:
        capture = cv2.VideoCapture(args.camera, backends[args.camera_backend])
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    tracker = HandTracker()
    finger_mode = args.control == "fingers"
    controller = (FingerMouse(bend_angle=args.bend_angle, release_angle=args.release_angle,
                              press_seconds=args.press_ms / 1000,
                              button_source=getattr(args, "button_source", "angles"),
                              difference_press=getattr(args, "difference_press", 20.),
                              difference_release=getattr(args, "difference_release", 8.))
                  if finger_mode else GestureMouse())
    landmarker = None
    held = set()
    enabled = False
    frames = 0
    prediction_ms = []
    started = perf_counter()
    counts = Counter()
    actions = Counter()
    executed = Counter()
    recording = None
    recording_started = None
    recorded_frames = 0
    event_stream = None
    if getattr(args, "events", None):
        args.events.parent.mkdir(parents=True, exist_ok=True)
        event_stream = args.events.open("w", encoding="utf-8", buffering=1)
    def release_held(reason):
        released = release_buttons(mouse, held)
        if released:
            executed["button_up"] += len(released)
        if released and event_stream is not None:
            event_stream.write(json.dumps({"type": "release", "reason": reason, "frame": frames,
                                          "seconds": perf_counter() - started,
                                          "executed_actions": [asdict(MouseAction("button_up", button=b))
                                                               for b in released]}) + "\n")
    last_feedback, feedback_until = "", 0.0
    fps, last_frame_time = 0.0, perf_counter()
    window = "Gesture Mouse"
    try:
        if not capture.isOpened():
            raise SystemExit("Could not open the video source")
        if finger_mode:
            landmarker = HandLandmarks(args.landmark_model)
        video_fps = capture.get(cv2.CAP_PROP_FPS) if args.video else None
        if args.video and (not video_fps or not 0 < video_fps < 1000):
            video_fps = 30.
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            available, frame = capture.read()
            if not available:
                if not args.video or frames == 0:
                    raise SystemExit("Could not read a frame from the video source")
                break
            if not args.video and not args.no_mirror:
                frame = cv2.flip(frame, 1)
            inference_started = perf_counter()
            detections = predict(model, frame, args)
            selected = tracker.update(detections)
            frames += 1
            counts[selected.gesture if selected else "no_detection"] += 1
            # Replay uses source time, not how fast the machine decodes the file.
            seconds = (frames - 1) / video_fps if args.video else perf_counter() - started
            pose = None
            if finger_mode:
                pose = landmarker.detect(frame, selected, seconds)
                frame_actions = controller.update(pose, seconds)
            else:
                can_act = selected and (selected.gesture != "ok" or selected.confidence >= args.click_conf)
                action = controller.update(selected if can_act else None)
                frame_actions = [action] if action else []
            prediction_ms.append((perf_counter() - inference_started) * 1000)
            frame_executed = []
            for action in frame_actions:
                actions[action.kind] += 1
                failed = False
                if enabled:
                    try:
                        if action.kind == "button_down":
                            held.add(action.button)
                        send_action(mouse, action, screen)
                        if action.kind == "button_up":
                            held.discard(action.button)
                        executed[action.kind] += 1
                        frame_executed.append(action)
                    except mouse.FailSafeException:
                        enabled = False
                        failed = True
                        release_held("fail_safe")
                        controller.reset()
                        last_feedback = "Mouse paused by fail-safe"
                        feedback_until = perf_counter() + 1.5
                if action.kind in {"click", "scroll", "button_down", "button_up"} and not failed:
                    last_feedback = ("Left click" if action.kind == "click" else
                                     f"Scroll {action.steps:+d}" if action.kind == "scroll" else
                                     f"{action.button.title()} {'down' if action.kind == 'button_down' else 'up'}")
                    feedback_until = perf_counter() + 0.6

            if event_stream:
                event_stream.write(json.dumps({
                    "type": "frame", "frame": frames, "seconds": perf_counter() - started,
                    "source_seconds": seconds, "control": args.control,
                    "gesture": selected.gesture if selected else None,
                    "confidence": selected.confidence if selected else None,
                    "pose": asdict(pose) if pose else None,
                    "button_thresholds": {"bend_angle": args.bend_angle,
                                          "release_angle": args.release_angle,
                                          "press_ms": args.press_ms,
                                          "source": controller.button_source,
                                          "difference_press": controller.difference_press,
                                          "difference_release": controller.difference_release} if finger_mode else None,
                    "button_signal": controller.button_signal if finger_mode else None,
                    "landmarks": landmarker.diagnostics if landmarker is not None else None,
                    "mirrored": not args.video and not args.no_mirror,
                    "detection_box": list(selected.box) if selected else None,
                    "state": controller.status if finger_mode else None,
                    "mouse_enabled": enabled, "suggested_actions": [asdict(a) for a in frame_actions],
                    "executed_actions": [asdict(a) for a in frame_executed],
                }) + "\n")

            if args.headless:
                continue
            now = perf_counter()
            instantaneous = 1 / max(now - last_frame_time, 1e-6)
            fps = instantaneous if frames == 1 else 0.85 * fps + 0.15 * instantaneous
            last_frame_time = now
            if now >= feedback_until:
                last_feedback = ""
            draw(frame, selected, enabled, mouse is not None, fps, last_feedback, pose,
                 landmarker.points if landmarker else (), controller.status if finger_mode else None)
            if getattr(args, "record", None):
                if recording is None:
                    args.record.parent.mkdir(parents=True, exist_ok=True)
                    recording = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"),
                                                20, (frame.shape[1], frame.shape[0]))
                    if not recording.isOpened():
                        raise RuntimeError(f"Cannot open recording: {args.record}")
                    recording_started = perf_counter()
                target_frames = round((perf_counter() - recording_started) * 20) + 1
                while recorded_frames < target_frames:
                    recording.write(frame)
                    recorded_frames += 1
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" ") and mouse is not None:
                release_held("space_toggle")
                enabled = not enabled
                if finger_mode:
                    px, py = mouse.position()
                    controller.reset(position=((px - 8) / (screen[0] - 17), (py - 8) / (screen[1] - 17)))
                else:
                    controller.reset()
                last_feedback = ""
    finally:
        try:
            release_held("shutdown")
        finally:
            try:
                if landmarker is not None:
                    landmarker.close()
            finally:
                capture.release()
                if recording is not None:
                    recording.release()
                if event_stream is not None:
                    event_stream.close()
                if not args.headless:
                    cv2.destroyAllWindows()
    elapsed = perf_counter() - started
    summary = {"frames": frames, "elapsed_seconds": elapsed,
               "pipeline_fps": frames / elapsed if elapsed else 0,
               "prediction_ms": {"mean": mean(prediction_ms), "median": median(prediction_ms),
                                 "first_frame": prediction_ms[0]} if prediction_ms else {},
               "device": args.device, "imgsz": args.imgsz,
               "control": args.control, "landmark_model": str(args.landmark_model) if finger_mode else None,
               "button_source": controller.button_source if finger_mode else None,
               "prediction_scope": "YOLO + hand landmarks + controller" if finger_mode else "YOLO + controller",
               "weights": str(args.weights.resolve()),
               "detections": counts, "suggested_actions": actions,
               "executed_actions": executed}
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description="Run a gesture-controlled mouse with a phone or webcam")
    parser.add_argument("--weights", type=Path, required=True, help="Local gesture detection checkpoint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Index of the webcam or phone virtual camera")
    source.add_argument("--stream", help="HTTP MJPEG or RTSP video URL from the phone")
    source.add_argument("--video", type=Path)
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--device", default="cpu", help="Device for local inference")
    parser.add_argument("--imgsz", type=int, default=416, help="Image size for local inference")
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--click-conf", type=float, default=0.75)
    parser.add_argument("--control", choices=("fingers", "gestures"), default="fingers",
                        help="Finger buttons (default) or original static-gesture baseline")
    parser.add_argument("--landmark-model", type=Path,
                        default=models_dir() / "hand_landmarker.task")
    parser.add_argument("--bend-angle", type=float, default=DEFAULT_BEND_ANGLE)
    parser.add_argument("--release-angle", type=float, default=DEFAULT_RELEASE_ANGLE)
    parser.add_argument("--press-ms", type=float, default=70)
    parser.add_argument("--button-source", choices=("difference", "angles"), default="difference")
    parser.add_argument("--difference-press", type=float, default=20.)
    parser.add_argument("--difference-release", type=float, default=8.)
    parser.add_argument("--mouse", action="store_true", help="Allow Space to enable live system mouse control")
    parser.add_argument("--headless", action="store_true", help="Read a video without opening a window")
    parser.add_argument("--metrics", type=Path, help="Write measured local pipeline speed and counts to JSON")
    parser.add_argument("--record", type=Path, help="Save the annotated camera preview as MP4")
    parser.add_argument("--events", type=Path, help="Save per-frame gestures and suggested actions as JSONL")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing detector weights: {args.weights}")
    if not 0 < args.conf <= args.click_conf <= 1:
        parser.error("Require 0 < --conf <= --click-conf <= 1")
    if not 0 < args.bend_angle < args.release_angle < 180 or not 0 < args.press_ms <= 250:
        parser.error("Require 0 < --bend-angle < --release-angle < 180 and 0 < --press-ms <= 250")
    if not 0 <= args.difference_release < args.difference_press <= 180:
        parser.error("Require 0 <= --difference-release < --difference-press <= 180")
    if args.control == "fingers" and not args.landmark_model.is_file():
        parser.error(f"Missing landmarks model: {args.landmark_model}. Extract the complete client ZIP.")
    if args.video and args.mouse:
        parser.error("System mouse control is available with a live camera")
    if args.headless and not args.video:
        parser.error("--headless requires --video")
    if args.headless and args.record:
        parser.error("--record requires the visible preview")
    from ultralytics import YOLO

    try:
        model = YOLO(str(args.weights.resolve()), task="detect")
        if model.task != "detect" or not REQUIRED_GESTURES.issubset(model.names.values()):
            parser.error(f"Use a detection checkpoint with classes {', '.join(CLASSES[:4])}")
        run(model, args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Gesture Mouse: {error}\n")


if __name__ == "__main__":
    main()
