"""Experimental RGB camera/video preview. Never sends system mouse input."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ipn_data import LABELS, MEANINGS
from rgb_model import RGBGestureNet


class RGBPredictor:
    def __init__(self, checkpoint, device="cpu", crop_metadata=None, detector_weights=None, cropper=None):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        self.cropper = None
        if self.config.get("input_view", "full") == "hand_crop":
            if cropper is None:
                if crop_metadata is None or detector_weights is None:
                    raise ValueError("Hand-crop weights require --crop-metadata and --detector-weights")
                from preview_crop_rgb import PreviewCropper
                cropper = PreviewCropper(self.config, crop_metadata, detector_weights, device)
            self.cropper = cropper
        elif crop_metadata is not None or detector_weights is not None or cropper is not None:
            raise ValueError("Full-image weights do not use crop preprocessing")
        if self.config["labels"] != list(LABELS):
            raise ValueError("Unknown RGB model label order")
        self.device = device
        self.model = RGBGestureNet(variant=self.config["variant"], use_geometry=self.config.get("geometry", False)).to(device).eval()
        self.model.load_state_dict(saved["model"])
        self.length = 1 if self.config["variant"] == "frame" else self.config["clip_length"]
        self.features = deque(maxlen=self.length)
        self.geometries = deque(maxlen=self.length)
        self.last_crop = None

    def reset(self):
        self.features.clear()
        self.geometries.clear()
        self.last_crop = None
        if self.cropper:
            self.cropper.reset()

    @torch.inference_mode()
    def predict(self, image):
        geometry = None
        if self.cropper:
            image, geometry, self.last_crop = self.cropper.prepare(image)
        image = cv2.cvtColor(cv2.resize(image, (self.config["imgsz"], self.config["imgsz"])), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(self.device, dtype=torch.float32)
        self.features.append(self.model.encoder((tensor / 127.5 - 1.).unsqueeze(0)))
        features = torch.stack(list(self.features), dim=1)
        trajectory = None
        if self.config.get("geometry", False):
            self.geometries.append(torch.tensor(geometry, dtype=torch.float32, device=self.device))
            trajectory = torch.stack(list(self.geometries)).unsqueeze(0)
        probabilities = self.model.classify_features(features, trajectory).softmax(dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        return LABELS[index.item()], float(confidence), len(self.features) == self.length


def run(args):
    torch.set_num_threads(4)
    predictor = RGBPredictor(args.weights, args.device, args.crop_metadata, args.detector_weights)
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    frame_count, predictions, last_sample, latest = 0, 0, None, None
    started = perf_counter()
    event_stream = None
    if args.events:
        args.events.parent.mkdir(parents=True, exist_ok=True)
        event_stream = args.events.open("w", encoding="utf-8")
    try:
        if not capture.isOpened():
            raise OSError("Could not open camera/video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        while True:
            available, frame = capture.read()
            if not available:
                if not args.video or not frame_count:
                    raise OSError("Could not read camera/video frame")
                break
            seconds = frame_count / fps if args.video else perf_counter() - started
            frame_count += 1
            if not args.video and not args.no_mirror:
                frame = cv2.flip(frame, 1)
            if last_sample is None or seconds - last_sample + 1e-9 >= args.sample_ms / 1000:
                if last_sample is not None and seconds - last_sample > .5:
                    predictor.reset()
                label, confidence, ready = predictor.predict(frame)
                latest = {"frame": frame_count, "source_seconds": seconds, "label": label,
                          "meaning": MEANINGS[LABELS.index(label)], "confidence": confidence,
                          "window_ready": ready, "accepted": ready and confidence >= args.conf,
                          "system_input_sent": False, "crop": predictor.last_crop}
                if event_stream:
                    event_stream.write(json.dumps(latest) + "\n")
                predictions += 1
                last_sample = seconds
            if not args.headless:
                text = (f"{latest['meaning']}  {latest['confidence']:.2f}" if latest and latest["accepted"]
                        else "Warming up" if latest and not latest["window_ready"] else "Uncertain")
                cv2.putText(frame, "RGB preview - mouse disabled", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (80, 220, 240), 2)
                cv2.putText(frame, text, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .6, (80, 220, 240), 2)
                cv2.imshow("RGB gesture preview", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty("RGB gesture preview", cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        capture.release()
        if event_stream:
            event_stream.close()
        if not args.headless:
            cv2.destroyAllWindows()
    elapsed = perf_counter() - started
    result = {"frames": frame_count, "predictions": predictions, "elapsed_seconds": elapsed,
              "pipeline_fps": frame_count / elapsed if elapsed else 0., "sample_ms": args.sample_ms,
              "device": args.device, "variant": predictor.config["variant"],
              "input_view": predictor.config.get("input_view", "full"),
              "geometry": predictor.config.get("geometry", False),
              "input_pipeline_sha256": predictor.config.get("input_pipeline_sha256"),
              "system_input_sent": False, "live_interaction_accuracy": "not_measured"}
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--crop-metadata", type=Path, help="Matching crop_manifest.json for crop-trained weights")
    parser.add_argument("--detector-weights", type=Path, help="YOLO localization weights with the recorded SHA-256")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-ms", type=float, default=100)
    parser.add_argument("--conf", type=float, default=.6)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if not args.weights.is_file() or not 0 < args.conf <= 1 or not 0 < args.sample_ms <= 500:
        parser.error("Require local weights, 0 < --conf <= 1 and 0 < --sample-ms <= 500")
    if args.headless and not args.video:
        parser.error("--headless requires --video")
    run(args)


if __name__ == "__main__":
    main()
