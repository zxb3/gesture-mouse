"""Pretrained landmarks + self-trained gesture preview; no operating-system input."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import deque
from datetime import datetime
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
from preview_camera import LatestCamera


class LandmarkExtractor:
    def __init__(self, weights, pipeline):
        if sha256(weights) != pipeline["model_sha256"]:
            raise ValueError("Hand landmark model differs from training")
        if importlib.metadata.version("mediapipe") != pipeline["mediapipe"]:
            raise ValueError("MediaPipe version differs from training")
        for name, key in (("experiments/legacy_pipeline/landmark_features.py", "feature_code_sha256"), ("experiments/legacy_pipeline/extract_landmarks.py", "extract_code_sha256")):
            if sha256(Path(__file__).resolve().parents[2] / name) != pipeline[key]:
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
        return self.classify(features), points, features[:, -1]

    @torch.inference_mode()
    def classify(self, features):
        tensor = torch.from_numpy(features).unsqueeze(0).unsqueeze(0).to(self.device)
        self.features.append(self.model.encode_frames(tensor))
        probabilities = self.model.classify_features(torch.cat(list(self.features), dim=1)).softmax(1)[0]
        confidence, label = probabilities.max(0)
        return {"label": LABELS[label.item()], "meaning": MEANINGS[label.item()], "confidence": float(confidence),
                "window_ready": len(self.features) == self.features.maxlen,
                "hand_count": int(features[:, -1].sum()), "system_input_sent": False}


def draw_landmarks(image, points, masks, confidence=None, threshold=.35):
    """Draw only reliable in-frame endpoints; confidence is never used as depth."""
    height, width = image.shape[:2]
    for slot, (hand, valid) in enumerate(zip(points, masks)):
        if not valid:
            continue
        scores = np.ones(len(hand)) if confidence is None else np.asarray(confidence[slot])
        visible = (scores >= threshold) & np.isfinite(hand).all(axis=1)
        visible &= ((hand[:, :2] >= 0) & (hand[:, :2] <= 1)).all(axis=1)
        xy = [(round(p[0] * width), round(p[1] * height)) for p in hand]
        for a, b in EDGES:
            if visible[a] and visible[b]:
                cv2.line(image, xy[a], xy[b], (50, 230, 50), 1, cv2.LINE_AA)
        for point, show in zip(xy, visible):
            if show:
                cv2.circle(image, point, 2, (0, 20, 255), -1)


def save_pose_snapshot(folder, image, record):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stem}.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save raw snapshot: {path}")
    record = dict(record, image=path.name, image_sha256=sha256(path),
                  annotation_type="model prediction; not manually verified joints")
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def run(args, predictor=None):
    torch.set_num_threads(4)
    if predictor is None:predictor = LandmarkPredictor(args.weights, args.task, args.device)
    backends = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    camera = None if args.video else LatestCamera(args.camera, backends[getattr(args, "camera_backend", "auto")])
    capture = cv2.VideoCapture(str(args.video)) if args.video else None
    stream, count, predictions, last_sample, latest = None, 0, 0, None, None
    points, masks = np.zeros((2, 21, 3)), np.zeros(2)
    started = perf_counter()
    inference_times, capture_ages, snapshots, dropped = [], [], 0, 0
    last_capture_index = 0
    try:
        if capture is not None and not capture.isOpened():
            raise OSError("Could not open video/camera")
        if args.events:
            args.events.parent.mkdir(parents=True, exist_ok=True)
            stream = args.events.open("w", encoding="utf-8", buffering=1)
        fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else 30.
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        while True:
            if camera is not None:
                sample = camera.read()
                image, available = sample.image, True
                dropped += max(0, sample.index - last_capture_index - 1)
                last_capture_index = sample.index
                captured_at, capture_index = sample.captured_at, sample.index
                seconds = max(0., captured_at - started)
            else:
                available, image = capture.read()
                seconds, captured_at, capture_index = count / fps, perf_counter(), count + 1
            if not available:
                if not args.video or count == 0:
                    raise OSError("Could not decode video/camera frame")
                break
            count += 1
            if not args.video and not args.no_mirror:image = cv2.flip(image, 1)
            due = last_sample is None or seconds - last_sample + 1e-9 >= args.sample_ms / 1000
            # Displayed points must always belong to the displayed frame.
            # TCN sampling stays independent of the camera/display frame rate.
            if due or not args.headless:
                before = perf_counter()
                features, points = predictor.extractor.process(image)
                masks = features[:, -1]
                inference_ms = (perf_counter() - before) * 1000
                inference_times.append(inference_ms)
            if due:
                if last_sample is not None and seconds - last_sample > .5:predictor.reset()
                latest = predictor.classify(features)
                latest.update(frame=count, source_seconds=seconds,
                              accepted=latest["window_ready"] and latest["confidence"] >= args.conf)
                predictions += 1;last_sample = seconds
            if due or not args.headless:
                age_ms = (perf_counter() - captured_at) * 1000 if camera is not None else 0.
                capture_ages.append(age_ms)
                confidence = getattr(predictor.extractor, "point_confidence", None)
                record = dict(latest or {}, frame=count, source_seconds=seconds, capture_index=capture_index,
                              classification_source_seconds=latest.get("source_seconds") if latest else None,
                              hand_count=int(masks.sum()),
                              points=points.tolist(), hand_mask=masks.tolist(),
                              point_confidence=confidence.tolist() if confidence is not None else None,
                              pose_inference_ms=inference_ms, capture_age_ms=age_ms,
                              classifier_updated=due, mirrored=not args.video and not args.no_mirror,
                              model=None if predictor.config["variant"] == "pose_only" else str(args.weights),
                              pose_model=str(getattr(args, "pose_weights", "")))
                if stream:stream.write(json.dumps(record) + "\n")
            if not args.headless:
                raw_image = image.copy()
                draw_landmarks(image, points, masks, confidence, getattr(args, "point_conf", .35))
                text = (f"{latest['meaning']} {latest['confidence']:.2f}" if latest and latest["accepted"]
                        else "Warming up" if latest and not latest["window_ready"] else "Uncertain")
                cv2.putText(image, "Landmark preview - mouse disabled", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 240, 240), 2)
                cv2.putText(image, text, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 240, 240), 2)
                cv2.putText(image, f"{count / max(perf_counter()-started, .001):.1f} FPS | pose {inference_ms:.0f} ms | age {age_ms:.0f} ms | S: save raw",
                            (10, 78), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 240, 240), 1)
                cv2.imshow("Landmark gesture preview", image)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty("Landmark gesture preview", cv2.WND_PROP_VISIBLE) < 1:break
                if key in (ord("s"), ord("S")):
                    path = save_pose_snapshot(getattr(args, "snapshot_dir", Path("runs/pose_snapshots")), raw_image, record)
                    snapshots += 1
                    print(f"Saved raw snapshot: {path}", flush=True)
    finally:
        if camera is not None:camera.close()
        if capture is not None:capture.release()
        predictor.extractor.close()
        if stream:stream.close()
        if not args.headless:cv2.destroyAllWindows()
    elapsed = perf_counter() - started
    result = {"frames": count, "predictions": predictions, "elapsed_seconds": elapsed,
              "pipeline_fps": count / elapsed if elapsed else 0., "variant": predictor.config["variant"],
              "classifier_device": None if predictor.config["variant"] == "pose_only" else args.device,
              "landmark_device": getattr(predictor.extractor, "device", "CPU"), "sample_ms": args.sample_ms,
              "system_input_sent": False, "live_interaction_accuracy": "not_measured"}
    result.update(camera_mode="latest_frame" if camera is not None else "video",
                  discarded_camera_frames=dropped, snapshots=snapshots,
                  pose_inference_ms=float(np.mean(inference_times)) if inference_times else None,
                  capture_age_ms=float(np.mean(capture_ages)) if capture_ages else None)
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
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--point-conf", type=float, default=.35)
    parser.add_argument("--snapshot-dir", type=Path, default=Path("runs/pose_snapshots"))
    args = parser.parse_args()
    if not args.weights.is_file() or not args.task.is_file() or not 0 < args.conf <= 1 or not 0 < args.sample_ms <= 500:
        parser.error("Require local weights/task, confidence in (0,1], sample interval in (0,500] ms")
    if args.headless and not args.video:parser.error("--headless requires --video")
    run(args)
