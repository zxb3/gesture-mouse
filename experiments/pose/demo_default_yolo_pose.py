"""Preview official COCO body-pose weights on the local webcam."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import torch

from preview_camera import LatestCamera


def main(args):
    from ultralytics import YOLO
    torch.set_num_threads(4)
    model = YOLO(str(args.weights), task="pose")
    if list(model.model.kpt_shape) != [17, 3]:
        raise ValueError("This demonstration requires the default 17-point COCO body model")
    args.output.mkdir(parents=True, exist_ok=True)
    weight_sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    (args.output / "model.json").write_text(json.dumps({"weights": str(args.weights.resolve()),
        "sha256": weight_sha, "keypoints": 17, "device": "cpu", "system_input_sent": False}, indent=2))
    title = "Official YOLO11n-Pose - body skeleton"
    camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
    frames, started = 0, perf_counter()
    print("Starting official 17-point body pose webcam preview", flush=True)
    try:
        with (args.output / "events.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            while True:
                sample = camera.read()
                image = cv2.flip(sample.image, 1)
                before = perf_counter()
                result = model.predict(image, imgsz=640, conf=.25, device="cpu", verbose=False)[0]
                elapsed_ms = (perf_counter() - before) * 1000
                frames += 1
                canvas = result.plot(kpt_radius=3, kpt_line=True, labels=False)
                fps = frames / max(perf_counter() - started, .001)
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 72), (25, 25, 25), -1)
                for y, text in [(23, "Official YOLO11n-Pose | 17 BODY points | Esc/Q: quit"),
                                (48, f"{fps:.1f} FPS | inference {elapsed_ms:.0f} ms | people {len(result.boxes)}"),
                                (66, "Includes wrists; does not locate finger joints")]:
                    cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 240, 240), 1, cv2.LINE_AA)
                stream.write(json.dumps({"frame": frames, "capture_index": sample.index,
                    "inference_ms": elapsed_ms, "people": len(result.boxes),
                    "points_xy_confidence": result.keypoints.data.cpu().tolist(),
                    "system_input_sent": False}) + "\n")
                cv2.imshow(title, canvas)
                if frames == 1:print("Preview window ready", flush=True)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.close()
        cv2.destroyAllWindows()
        (args.output / "metrics.json").write_text(json.dumps({"frames": frames,
            "elapsed_seconds": perf_counter()-started, "system_input_sent": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n-pose.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/default_yolo_pose"))
    main(parser.parse_args())
