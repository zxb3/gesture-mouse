"""Guided raw-video capture for index-only and middle-only personal calibration.

Prompts describe intended actions, never verified ground truth. Each recording
round belongs to one split; the final two rounds are reserved before capture.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "experiments/legacy_pipeline"))

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ipn_data import sha256
from preview_camera import LatestCamera


SPLITS = ("train", "train", "train", "val", "test")
POSITIONS = ("手放画面中央，正常距离", "手稍微靠左，改变一点距离", "手稍微靠右，动作可快慢交替",
             "换一个位置和距离，按自然习惯做", "再换一个位置，动作可快慢交替")
DURATION = 48.


def instruction(seconds):
    """Return a capture cue, not a gesture annotation."""
    if seconds < 8:
        return {"prompt": "neutral", "phase": "move", "cycle": -1,
                "text": "食指和中指伸直，缓慢移动手掌"}
    block = 0 if seconds < 24 else 1 if seconds < 40 else 2
    start = (8., 24., 40.)[block]
    offset = seconds - start
    cycle, position = int(offset // 4), offset % 4
    action = ("left_click", "right_click", "other")[block]
    finger = ("只弯食指（中指尽量伸直）", "只弯中指（食指尽量伸直）", "食指和中指一起弯曲（非点击）")[block]
    phase = "straight" if position < 1 else "bend" if position < 1.8 else "hold" if position < 2.5 else "release"
    text = {"straight": "两指伸直，准备", "bend": "缓慢弯下", "hold": "保持弯曲", "release": "伸直复位，稍停"}[phase]
    return {"prompt": action, "phase": phase, "cycle": cycle,
            "text": finger + "\n" + text}


def banner(image, lines, font):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, min(canvas.height, 135)), fill=(18, 18, 18))
    y = 7
    for line in lines:
        draw.text((10, y), line, font=font, fill=(255, 235, 60))
        y += 29
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def record(args):
    if args.resume:
        plan_path = args.output / "plan.json"
        if not plan_path.is_file() or json.loads(plan_path.read_text()).get("schema") != "finger-calibration-plan-v1":
            raise ValueError("Resume requires an existing calibration directory with its original plan")
        completed = []
        for i in range(1, len(SPLITS) + 1):
            meta_path = args.output / f"round_{i:02d}" / "session.json"
            if not meta_path.exists():
                break
            meta = json.loads(meta_path.read_text())
            if meta.get("status") != "complete" or meta.get("split") != SPLITS[i-1]:
                raise ValueError(f"round_{i:02d} is incomplete; preserve and inspect it before resuming")
            completed.append(i)
        number = len(completed)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        number = 0
        (args.output / "plan.json").write_text(json.dumps({"schema": "finger-calibration-plan-v1",
            "splits": list(SPLITS), "round_seconds": DURATION,
            "left_click": "index-only flexion", "right_click": "middle-only flexion",
            "other": "both fingers flex together", "prompt_is_ground_truth": False,
            "raw_data_location": "local only", "system_input_sent": False}, indent=2))
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 21)
    camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
    title = "Finger calibration recorder"
    writer, session, rows, start = None, None, [], None

    def finish(status):
        nonlocal writer, session, rows
        if writer is None:
            return
        writer.release();writer = None
        (session / "timestamps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta = json.loads((session / "session.json").read_text())
        meta.update(status=status, frames=len(rows), video_sha256=sha256(session / "video.avi"),
                    timestamps_sha256=sha256(session / "timestamps.jsonl"))
        (session / "session.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps({"round": number+1, "status": status, "frames": len(rows), "session": str(session)}), flush=True)

    try:
        while True:
            sample = camera.read()
            raw = sample.image
            now = sample.captured_at
            lines = []
            if number >= len(SPLITS):
                lines = ["5 轮采集已完成，原始录像已保存", "接下来会回放核对标注，再训练", "按 Q / Esc 关闭窗口"]
            elif writer is None:
                lines = [f"第 {number+1}/5 轮，约 48 秒：按空格开始", POSITIONS[number],
                         "跟随文字做动作；始终让两根手指在画面内", "Q / Esc 提前结束；原始录像仅保存在本机"]
            else:
                seconds = max(0., now - start)
                if seconds >= DURATION:
                    finish("complete")
                    number += 1
                    continue
                cue = instruction(seconds)
                writer.write(raw)
                rows.append({"frame": len(rows), "seconds": seconds, "capture_index": sample.index,
                             **cue})
                lines = [f"正在录制 {number+1}/5 轮  {seconds:04.1f}/48 秒",
                         *cue["text"].split("\n"), "Q / Esc 可提前结束"]
            display = banner(cv2.flip(raw, 1), lines, font)
            cv2.imshow(title, display)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32 and writer is None and number < len(SPLITS):
                session = args.output / f"round_{number+1:02d}"
                session.mkdir()
                h, w = raw.shape[:2]
                writer = cv2.VideoWriter(str(session / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30., (w, h))
                if not writer.isOpened():
                    raise OSError("Cannot create raw camera recording")
                metadata = {"schema": "mouse-session-v1", "status": "recording", "person": "me",
                    "session": session.name, "split": SPLITS[number], "video": "video.avi",
                    "created_utc": datetime.now(timezone.utc).isoformat(), "width": w, "height": h,
                    "nominal_fps": 30., "raw_mirrored": False, "prompt_is_ground_truth": False,
                    "protocol": "index-only left; middle-only right; both other", "system_input_sent": False}
                (session / "session.json").write_text(json.dumps(metadata, indent=2) + "\n")
                rows, start = [], perf_counter()
    finally:
        finish("incomplete")
        camera.close();cv2.destroyAllWindows()
        (args.output / "capture_status.json").write_text(json.dumps({"completed_rounds": number,
            "required_rounds": len(SPLITS), "complete": number == len(SPLITS)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Continue after completed rounds without overwriting files")
    record(parser.parse_args())
