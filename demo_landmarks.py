"""Pretrained landmarks + self-trained gesture preview; no operating-system input."""
import argparse
from collections import deque
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from audit_landmarks import EDGES
from ipn_data import LABELS, MEANINGS, sha256
from landmark_features import encode_hand, fingerprint
from landmark_model import LandmarkGestureNet


class LandmarkExtractor:
    def __init__(self, weights, pipeline):
        if sha256(weights) != pipeline["model_sha256"]:
            raise ValueError("Hand landmark model differs from training")
        if importlib.metadata.version("mediapipe") != pipeline["mediapipe"]:
            raise ValueError("MediaPipe version differs from training")
        for name, key in (("landmark_features.py", "feature_code_sha256"), ("extract_landmarks.py", "extract_code_sha256")):
            if sha256(Path(__file__).with_name(name)) != pipeline[key]:
                raise ValueError("Landmark implementation differs from training")
        import mediapipe as mp
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(weights).resolve())),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=pipeline["num_hands"],
            min_hand_detection_confidence=pipeline["confidence"],
            min_hand_presence_confidence=pipeline["confidence"])
        self.task = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def process(self, image):
        height, width = image.shape[:2]
        result = self.task.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        features, points = np.zeros((2, 72), np.float32), np.zeros((2, 21, 3), np.float32)
        for slot, hand in enumerate(sorted(result.hand_landmarks, key=lambda hand: hand[0].x)[:2]):
            predicted = np.asarray([(p.x, p.y, p.z) for p in hand], np.float32)
            encoded = encode_hand(predicted, width, height)
            if encoded[-1] == 1:
                features[slot], points[slot] = encoded, predicted
        return features, points

    def close(self):
        self.task.close()


class LandmarkPredictor:
    def __init__(self, checkpoint, task=None, device="cpu", extractor=None):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        if self.config.get("input_ablation") is not None:
            raise ValueError("Use a full-input checkpoint for the camera preview")
        if self.config["labels"] != list(LABELS):
            raise ValueError("Unknown landmark label order")
        pipeline = self.config["landmark_estimator"]
        if fingerprint(pipeline) != self.config["pipeline_sha256"]:
            raise ValueError("Invalid landmark pipeline fingerprint")
        self.model = LandmarkGestureNet(self.config["variant"]).to(device).eval()
        self.model.load_state_dict(saved["model"])
        self.device = device
        self.extractor = extractor if extractor is not None else LandmarkExtractor(task, pipeline)
        self.features = deque(maxlen=self.config["clip_length"])

    def reset(self):
        self.features.clear()

    @torch.inference_mode()
    def predict(self, image):
        features, points = self.extractor.process(image)
        tensor = torch.from_numpy(features).unsqueeze(0).unsqueeze(0).to(self.device)
        self.features.append(self.model.encode_frames(tensor))
        probabilities = self.model.classify_features(torch.cat(list(self.features), dim=1)).softmax(1)[0]
        confidence, label = probabilities.max(0)
        return {"label": LABELS[label.item()], "meaning": MEANINGS[label.item()], "confidence": float(confidence),
                "window_ready": len(self.features) == self.features.maxlen,
                "hand_count": int(features[:, -1].sum()), "system_input_sent": False}, points, features[:, -1]


def run(args, predictor=None):
    torch.set_num_threads(4)
    if predictor is None:predictor = LandmarkPredictor(args.weights, args.task, args.device)
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    stream, count, predictions, last_sample, latest = None, 0, 0, None, None
    points, masks = np.zeros((2, 21, 3)), np.zeros(2)
    started = perf_counter()
    try:
        if not capture.isOpened():
            raise OSError("Could not open video/camera")
        if args.events:
            args.events.parent.mkdir(parents=True, exist_ok=True)
            stream = args.events.open("w", encoding="utf-8")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        while True:
            available, image = capture.read()
            if not available:
                if not args.video or count == 0:
                    raise OSError("Could not decode video/camera frame")
                break
            seconds = count / fps if args.video else perf_counter() - started
            count += 1
            if not args.video and not args.no_mirror:image = cv2.flip(image, 1)
            if last_sample is None or seconds - last_sample + 1e-9 >= args.sample_ms / 1000:
                if last_sample is not None and seconds - last_sample > .5:predictor.reset()
                latest, points, masks = predictor.predict(image)
                latest.update(frame=count, source_seconds=seconds,
                              accepted=latest["window_ready"] and latest["confidence"] >= args.conf)
                if stream:stream.write(json.dumps(latest) + "\n")
                predictions += 1;last_sample = seconds
            if not args.headless:
                height, width = image.shape[:2]
                for hand, valid in zip(points, masks):
                    if not valid:continue
                    xy = [(round(p[0] * width), round(p[1] * height)) for p in hand]
                    for a, b in EDGES:cv2.line(image, xy[a], xy[b], (50, 230, 50), 1)
                    for point in xy:cv2.circle(image, point, 2, (0, 20, 255), -1)
                text = (f"{latest['meaning']} {latest['confidence']:.2f}" if latest and latest["accepted"]
                        else "Warming up" if latest and not latest["window_ready"] else "Uncertain")
                cv2.putText(image, "Landmark preview - mouse disabled", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 240, 240), 2)
                cv2.putText(image, text, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 240, 240), 2)
                cv2.imshow("Landmark gesture preview", image)
                if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty("Landmark gesture preview", cv2.WND_PROP_VISIBLE) < 1:break
    finally:
        capture.release();predictor.extractor.close()
        if stream:stream.close()
        if not args.headless:cv2.destroyAllWindows()
    elapsed = perf_counter() - started
    result = {"frames": count, "predictions": predictions, "elapsed_seconds": elapsed,
              "pipeline_fps": count / elapsed if elapsed else 0., "variant": predictor.config["variant"],
              "classifier_device": args.device, "landmark_device": getattr(predictor.extractor, "device", "CPU"), "sample_ms": args.sample_ms,
              "system_input_sent": False, "live_interaction_accuracy": "not_measured"}
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/landmark_experimental/classifier.pt"))
    parser.add_argument("--task", type=Path, default=Path("models/hand_landmarker.task"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0);source.add_argument("--video", type=Path)
    parser.add_argument("--device", default="cpu");parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--sample-ms", type=float, default=100);parser.add_argument("--conf", type=float, default=.6)
    parser.add_argument("--events", type=Path);parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.task.is_file() or not 0 < args.conf <= 1 or not 0 < args.sample_ms <= 500:
        parser.error("Require local weights/task, confidence in (0,1], sample interval in (0,500] ms")
    if args.headless and not args.video:parser.error("--headless requires --video")
    run(args)
