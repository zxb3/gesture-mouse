"""Preview a reviewed four-class mouse model; no MediaPipe and no OS mouse events."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from demo_yolo_pose import YOLOPoseExtractor
from ipn_data import sha256
from landmark_features import fingerprint
from mouse_pseudo import LABELS, causal_indices
from train_mouse import make_model


def preview(args):
    torch.set_num_threads(4)
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["labels"] != list(LABELS) or config["pose_pipeline_sha256"] != fingerprint(config["pose_pipeline"]):
        raise ValueError("Unknown labels or pose fingerprint")
    for filename, key in (("experiments/legacy_pipeline/train_mouse.py", "model_code_sha256"), ("experiments/legacy_pipeline/landmark_model.py", "landmark_model_sha256"),
                          ("experiments/legacy_pipeline/rgb_model.py", "causal_block_sha256")):
        if sha256(Path(__file__).resolve().parents[2] / filename) != config[key]:raise ValueError("Action model implementation changed")
    model = make_model(config["dropout"]).to(args.device).eval()
    model.load_state_dict(saved["model"])
    extractor = YOLOPoseExtractor(args.pose_weights, config["pose_pipeline"], args.pose_device)
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    values, sample_times = deque(maxlen=512), deque(maxlen=512)
    latest, last_sample, stream, count, predictions = None, None, None, 0, 0
    started = perf_counter()
    try:
        if not capture.isOpened():raise OSError("Could not open camera/video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if args.video and (not np.isfinite(fps) or fps <= 0):raise ValueError("Video has invalid FPS")
        if args.events:
            args.events.parent.mkdir(parents=True, exist_ok=True);stream = args.events.open("w")
        while True:
            ok, image = capture.read()
            if not ok:
                if not args.video or not count:raise OSError("Source frame unavailable")
                break
            seconds = count / fps if args.video else perf_counter() - started
            count += 1
            if sample_times and seconds - sample_times[-1] > .25:
                values.clear();sample_times.clear()
            features, _ = extractor.process(image)
            values.append(features);sample_times.append(seconds)
            if last_sample is None or seconds - last_sample + 1e-8 >= .1:
                # Same wall-clock sampling/left padding as training, including variable camera FPS.
                indices = causal_indices(sample_times, seconds)
                window = np.asarray(values)[indices]
                with torch.inference_mode():
                    probability = model(torch.from_numpy(window).unsqueeze(0).to(args.device)).softmax(-1)[0]
                confidence, label = probability.max(0)
                latest = {"frame": count, "seconds": seconds, "label": LABELS[int(label)],
                          "confidence": float(confidence), "window_ready": seconds - sample_times[0] + 1e-8 >= 1.5,
                          "accepted": seconds - sample_times[0] + 1e-8 >= 1.5 and float(confidence) >= args.conf,
                          "system_input_sent": False}
                if stream:stream.write(json.dumps(latest) + "\n")
                last_sample = seconds;predictions += 1
            if not args.headless:
                display = cv2.flip(image, 1)
                text = f"{latest['label']} {latest['confidence']:.2f}" if latest else "Warming up"
                cv2.putText(display, "Mouse model preview - OS input disabled", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.putText(display, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
                cv2.imshow("Reviewed mouse model", display)
                if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty("Reviewed mouse model", cv2.WND_PROP_VISIBLE) < 1:break
    finally:
        capture.release();extractor.close()
        if stream:stream.close()
        if not args.headless:cv2.destroyAllWindows()
    if "mediapipe" in sys.modules:raise RuntimeError("Unexpected MediaPipe import")
    result = {"frames": count, "predictions": predictions, "mediapipe_imported": False, "system_input_sent": False,
              "continuous_video_false_clicks": "not_measured", "elapsed_seconds": perf_counter() - started}
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pose-weights", type=Path, default=Path("models/yolo_pose_domain/pose.pt"))
    source = parser.add_mutually_exclusive_group();source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path)
    parser.add_argument("--headless", action="store_true");parser.add_argument("--device", default="cpu")
    parser.add_argument("--pose-device", default="cpu");parser.add_argument("--conf", type=float, default=.7)
    parser.add_argument("--events", type=Path);parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if args.headless and not args.video:parser.error("--headless requires --video")
    if not 0 < args.conf <= 1:parser.error("Confidence must be in (0,1]")
    preview(args)
