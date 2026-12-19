"""YOLO hand pose + self-trained TCN preview; MediaPipe is not imported or needed."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/landmarks"))

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import torch
import numpy as np

from demo_landmarks import LandmarkPredictor, run
from ipn_data import sha256
from yolo_pose_features import encode_predictions


class YOLOPoseExtractor:
    def __init__(self, weights, pipeline, device="cpu"):
        if pipeline is not None:
            if sha256(weights) != pipeline["model_sha256"]:raise ValueError("Pose weights differ from training")
            if importlib.metadata.version("ultralytics") != pipeline["ultralytics"]:
                raise ValueError("Ultralytics version differs from training")
            for name, key in (("landmark_features.py", "feature_code_sha256"), ("yolo_pose_features.py", "adapter_code_sha256"),
                              ("extract_yolo_pose.py", "extract_code_sha256")):
                if sha256(Path(__file__).with_name(name)) != pipeline[key]:raise ValueError("Pose feature implementation changed")
        else:
            # Explicit pose-only diagnosis has no trained action-feature contract.
            pipeline = {"imgsz":640, "box_confidence":.25, "palm_confidence":.25}
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="pose")
        if list(self.model.model.kpt_shape) != [21, 3]:raise ValueError("Require a trained 21-point hand model")
        self.pipeline, self.device = pipeline, device
        self.point_confidence = None

    def process(self, image):
        result = self.model.predict(image, imgsz=self.pipeline["imgsz"], conf=self.pipeline["box_confidence"],
                                    device=self.device, max_det=4, agnostic_nms=True, verbose=False)[0]
        height, width = image.shape[:2]
        xy, scores = result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy()
        features, points = encode_predictions(xy, scores, width, height, self.pipeline["palm_confidence"])
        self.point_confidence = np.zeros((2, 21), np.float32)
        for slot in range(2):
            if not features[slot, -1]:continue
            # The adapter sorts accepted hands by wrist x; recover the matching
            # original detection for display confidence without changing TCN features.
            target = points[slot, :, :2] * np.asarray([width, height])
            index = np.argmin(np.square(xy - target).sum(axis=(1, 2)))
            self.point_confidence[slot] = scores[index]
        return features, points

    def close(self):pass


class PoseOnlyPredictor:
    def __init__(self, extractor):
        self.extractor = extractor
        self.config = {"variant":"pose_only"}

    def reset(self):pass

    def classify(self, features):
        count = int(features[:, -1].sum())
        return {"label":"POSE", "meaning":"pose_only", "confidence":1. if count else 0.,
                "window_ready":True, "hand_count":count, "system_input_sent":False}


def main(args):
    if args.pose_only:
        predictor = PoseOnlyPredictor(YOLOPoseExtractor(args.pose_weights, None, args.pose_device))
    else:
        saved = torch.load(args.weights, map_location="cpu", weights_only=True)
        pipeline = saved["config"]["landmark_estimator"]
        if pipeline.get("estimator") != "fine-tuned YOLO11n-Pose":raise ValueError("Expected the YOLO-Pose action classifier")
        extractor = YOLOPoseExtractor(args.pose_weights, pipeline, args.pose_device)
        predictor = LandmarkPredictor(args.weights, device=args.device, extractor=extractor)
    run(args, predictor=predictor)
    if "mediapipe" in sys.modules:raise RuntimeError("Unexpected MediaPipe import in YOLO-only preview")
    if args.metrics:
        metrics = json.loads(args.metrics.read_text())
        metrics.update(mediapipe_imported=False, deployment_requires_mediapipe=False)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo_pose_experimental/classifier.pt"))
    parser.add_argument("--pose-weights", type=Path, default=Path("models/yolo_pose_experimental/pose.pt"))
    parser.add_argument("--model-dir", type=Path, help="Directory containing classifier.pt and pose.pt; overrides individual paths")
    source = parser.add_mutually_exclusive_group();source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path)
    parser.add_argument("--device", default="cpu");parser.add_argument("--pose-device", default="cpu")
    parser.add_argument("--headless", action="store_true");parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--sample-ms", type=float, default=100);parser.add_argument("--conf", type=float, default=.6)
    parser.add_argument("--events", type=Path);parser.add_argument("--metrics", type=Path)
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--point-conf", type=float, default=.35)
    parser.add_argument("--snapshot-dir", type=Path, default=Path("runs/pose_snapshots"))
    parser.add_argument("--pose-only", action="store_true", help="Inspect unpaired pose weights; no TCN or action prediction")
    args = parser.parse_args()
    if args.model_dir:
        args.weights = args.model_dir / "classifier.pt";args.pose_weights = args.model_dir / "pose.pt"
    if (not args.pose_only and not args.weights.is_file()) or not args.pose_weights.is_file() or not 0 < args.conf <= 1 or not 0 < args.sample_ms <= 500 or not 0 <= args.point_conf <= 1:
        parser.error("Require local pose/classifier weights and valid confidence/sample interval")
    if args.headless and not args.video:parser.error("--headless requires --video")
    main(args)
