"""Guided recording for the fist (right-click) gesture calibration rounds."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from preview_camera import LatestCamera

PHASES = [
    ("neutral", "中立：食指、中指伸直，拇指展开", 2.5),
    ("left_click", "弯下食指（中指保持伸直）", 2.5),
    ("neutral", "伸直复位", 2.0),
    ("right_click", "握拳：四指全部弯曲握紧", 2.5),
    ("neutral", "伸直复位", 2.0),
    ("other", "食指 + 中指一起弯，无名指、小指保持伸直", 2.5),
    ("neutral", "伸直复位", 2.0),
]
FONT_CANDIDATES = ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")


def load_font(size):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def make_banner(title, subtitle, width, bg=(20, 26, 36), accent=(66, 211, 146)):
    image = Image.new("RGB", (width, 104), bg)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 6), fill=accent)
    draw.text((16, 14), title, font=load_font(26), fill=(232, 237, 244))
    draw.text((16, 60), subtitle, font=load_font(17), fill=(159, 176, 195))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def pip_angles(hand, width, height):
    metric = np.asarray(hand, np.float64) * np.array([width, height, width], np.float64)
    result = []
    for a, b, c in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
        u, v = metric[a] - metric[b], metric[c] - metric[b]
        d = np.linalg.norm(u) * np.linalg.norm(v)
        result.append(float(np.degrees(np.arccos(np.clip(np.dot(u, v) / d, -1, 1)))) if d > 1e-6 else None)
    return result


def beep():
    try:
        import winsound
        winsound.Beep(880, 90)
    except Exception:
        pass


def main(args):
    import mediapipe as mp
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5))
    camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
    window = "Fist gesture calibration - follow the top banner (Esc aborts)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    W, H = 640, 480
    phase_banners = {key: make_banner(text, "请按顶部提示保持动作，手放画面中央，掌心朝向摄像头", W)
                     for key, text, _ in PHASES}
    ready_banner = make_banner("准备录制：握拳右键校准（2 轮）",
                               "每轮约 32 秒：中立 → 食指弯 → 中立 → 握拳 → 中立 → 双指弯 → 中立", W)
    pause_banner = make_banner("本轮完成，休息 3 秒", "下一轮即将开始，保持手在画面内", W)
    started = time.perf_counter()
    prior_ms = -1
    last_banner_key = None
    rounds = [("round_04", "train"), ("round_05", "val")]
    if args.names:
        rounds = [(name, "train" if index < len(args.names) - 1 else "val")
                  for index, name in enumerate(args.names)]

    def show(frame, banner, remaining=None, note=""):
        display = cv2.flip(frame, 1)
        display[0:104] = banner
        if remaining is not None:
            cv2.putText(display, f"{remaining:4.1f}s", (W - 110, 100), cv2.FONT_HERSHEY_SIMPLEX, .7,
                        (66, 211, 146), 2, cv2.LINE_AA)
        if note:
            cv2.putText(display, note, (16, H - 16), cv2.FONT_HERSHEY_SIMPLEX, .6, (80, 80, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, display)
        if (cv2.waitKey(1) & 0xFF) == 27:
            raise KeyboardInterrupt

    def wait_phase(label_banner, seconds, camera_fn=None):
        nonlocal prior_ms, last_banner_key
        last_banner_key = None
        t0 = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= seconds:
                break
            sample = camera.read()
            frame = sample.image
            remaining = seconds - elapsed
            show(frame, label_banner, remaining)
            if camera_fn is not None:
                camera_fn(frame, sample.captured_at - started)

    # initial countdown
    for i in range(5, 0, -1):
        sample = camera.read()
        show(sample.image, ready_banner, float(i))
    for round_name, split in rounds:
        folder = args.output / round_name
        if folder.exists():
            raise FileExistsError(f"{folder} already exists; remove it before recording again")
        folder.mkdir(parents=True)
        writer = cv2.VideoWriter(str(folder / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (W, H))
        points_list, timestamps, rows = [], [], []
        phase_rows = []

        def record_frame(frame, timestamp):
            nonlocal prior_ms
            rows_count = len(points_list)
            points = np.zeros((2, 21, 3), np.float32)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = max(prior_ms + 1, int(round(timestamp * 1000)))
            prior_ms = timestamp_ms
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
            valid = False
            angles = [None, None, None, None]
            if result.hand_landmarks:
                pts = np.asarray([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], np.float32)
                points[0] = pts
                valid = True
                angles = pip_angles(pts, W, H)
            points_list.append(points)
            timestamps.append(timestamp)
            rows.append({"frame": rows_count, "seconds": round(timestamp, 4), "phase": last_banner_key,
                         "hands": int(valid), "valid_single_hand": bool(valid),
                         "index_angle": angles[0], "middle_angle": angles[1],
                         "ring_angle": angles[2], "pinky_angle": angles[3]})
            writer.write(frame)
            return valid

        for cycle in range(2):
            for phase_key, phase_text, duration in PHASES:
                banner = make_banner(f"第 {rounds.index((round_name, split)) + 1}/2 轮 · 第 {cycle + 1} 次循环 · {phase_text}",
                                     "保持动作到倒计时结束；手放画面中央，掌心朝向摄像头", W)
                last_banner_key = phase_key
                phase_rows.append((phase_key, len(points_list), phase_key, duration))
                beep()
                t0 = time.perf_counter()
                while True:
                    sample = camera.read()
                    frame = sample.image
                    elapsed = time.perf_counter() - t0
                    if elapsed >= duration:
                        break
                    valid = record_frame(frame, sample.captured_at - started)
                    remaining = duration - elapsed
                    display = cv2.flip(frame, 1)
                    display[0:104] = banner
                    cv2.putText(display, f"{remaining:4.1f}s", (W - 110, 100), cv2.FONT_HERSHEY_SIMPLEX, .7,
                                (66, 211, 146), 2, cv2.LINE_AA)
                    if not valid:
                        cv2.putText(display, "NO HAND - show hand in view!", (16, H - 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6, (80, 80, 255), 2, cv2.LINE_AA)
                    cv2.imshow(window, display)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        raise KeyboardInterrupt
        writer.release()
        np.savez(folder / "teacher_points.npz", points=np.stack(points_list), timestamps=np.asarray(timestamps))
        with (folder / "teacher_frames.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        session = {
            "schema": "fist-calibration-v1", "status": "complete", "person": "me",
            "session": round_name, "split": split, "video": "video.avi",
            "width": W, "height": H, "nominal_fps": 25.0, "raw_mirrored": False,
            "prompt_is_ground_truth": False, "frames": len(rows),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": "neutral / index-only bend / neutral / fist / neutral / two-finger bend / neutral",
        }
        (folder / "session.json").write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
        # diagnostics
        by_phase = {}
        for row in rows:
            if row["valid_single_hand"] and row["index_angle"] is not None:
                by_phase.setdefault(row["phase"], []).append(
                    (row["index_angle"], row["middle_angle"], row["ring_angle"], row["pinky_angle"]))
        print(f"[{round_name}] frames={len(rows)} phases=" + ", ".join(
            f"{k}:{len(v)}" for k, v in by_phase.items()), flush=True)
        for key, vals in by_phase.items():
            arr = np.asarray(vals, float)
            print(f"   {key:10s} median angles idx/mid/ring/pinky = "
                  f"{np.round(np.nanmedian(arr, axis=0), 0).tolist()}", flush=True)
        pause_t0 = time.perf_counter()
        while time.perf_counter() - pause_t0 < 3.0:
            sample = camera.read()
            show(sample.image, pause_banner, 3.0 - (time.perf_counter() - pause_t0))
    camera.close()
    cv2.destroyAllWindows()
    print("RECORDING_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/finger_calibration_20261205-182650/recordings"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--task", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--names", nargs="*", default=None)
    main(parser.parse_args())
