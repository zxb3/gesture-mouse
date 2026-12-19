"""Record raw front-camera video and actual frame times; prompts are not ground truth."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from time import perf_counter

import cv2

from ipn_data import sha256
from mouse_pseudo import LABELS


def record(args):
    for value in (args.person, args.session):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("Use anonymous ASCII person/session IDs")
    output = args.output / args.person / args.session
    if output.exists():
        raise FileExistsError("Choose a new session ID")
    capture = cv2.VideoCapture(args.camera)
    writer = None
    metadata = None
    rows, started, prompt = [], None, "neutral"
    try:
        if not capture.isOpened():
            raise OSError("Camera unavailable; run this command on the laptop with its front camera")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        while True:
            ok, image = capture.read()
            if not ok:
                raise OSError("Camera frame unavailable")
            now = perf_counter()
            if writer is not None:
                writer.write(image)
                rows.append({"frame": len(rows), "seconds": now - started, "prompt": prompt})
                if args.seconds and now - started >= args.seconds:
                    break
            display = cv2.flip(image, 1)
            text = f"REC {len(rows)} | prompt: {prompt}" if writer else "SPACE: start recording"
            for line, value in enumerate((text, "1 neutral | 2 index left | 3 two-finger right | 4 other", "Q/ESC: finish | raw video saved without overlays")):
                cv2.putText(display, value, (10, 25 + 25 * line), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
            cv2.imshow("Mouse training recorder", display)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty("Mouse training recorder", cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("1") <= key <= ord("4"):
                prompt = LABELS[key - ord("1")]
            if key == 32 and writer is None:
                output.mkdir(parents=True)
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(str(output / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (width, height))
                if not writer.isOpened():
                    raise OSError("MJPG video writer unavailable")
                metadata = {"schema": "mouse-session-v1", "status": "recording", "person": args.person,
                            "session": args.session, "split": args.split, "video": "video.avi",
                            "created_utc": datetime.now(timezone.utc).isoformat(), "width": width, "height": height,
                            "nominal_fps": args.fps, "raw_mirrored": False, "prompt_is_ground_truth": False,
                            "system_input_sent": False}
                (output / "session.json").write_text(json.dumps(metadata, indent=2) + "\n")
                started = perf_counter()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        if metadata is not None:
            (output / "timestamps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            metadata.update(status="complete" if len(rows) >= 2 else "incomplete", frames=len(rows),
                            video_sha256=sha256(output / "video.avi"),
                            timestamps_sha256=sha256(output / "timestamps.jsonl"))
            # An exceptional capture interruption is retained as incomplete, never a successful recording.
            import sys
            if sys.exc_info()[0] is not None:
                metadata["status"] = "incomplete"
            (output / "session.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"session_dir": str(output), "frames": len(rows), "recorded": metadata is not None}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", required=True)
    parser.add_argument("--session", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--output", type=Path, default=Path("data/mouse_sessions"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640);parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30);parser.add_argument("--seconds", type=float, default=120)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0 or args.seconds < 0:
        parser.error("Invalid recording dimensions/duration")
    record(args)
