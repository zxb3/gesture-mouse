"""YOLO hand pose + self-trained TCN preview; MediaPipe is not imported or needed."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import torch

from demo_landmarks import LandmarkPredictor, run
from ipn_data import sha256
from yolo_pose_features import encode_predictions


class YOLOPoseExtractor:
    def __init__(self, weights, pipeline, device="cpu"):
        if sha256(weights) != pipeline["model_sha256"]:raise ValueError("Pose weights differ from training")
        if importlib.metadata.version("ultralytics") != pipeline["ultralytics"]:
            raise ValueError("Ultralytics version differs from training")
        for name, key in (("landmark_features.py", "feature_code_sha256"), ("yolo_pose_features.py", "adapter_code_sha256"),
                          ("extract_yolo_pose.py", "extract_code_sha256")):
            if sha256(Path(__file__).with_name(name)) != pipeline[key]:raise ValueError("Pose feature implementation changed")
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="pose")
        if list(self.model.model.kpt_shape) != [21, 3]:raise ValueError("Require a trained 21-point hand model")
        self.pipeline, self.device = pipeline, device

    def process(self, image):
        result = self.model.predict(image, imgsz=self.pipeline["imgsz"], conf=self.pipeline["box_confidence"],
                                    device=self.device, max_det=4, agnostic_nms=True, verbose=False)[0]
        height, width = image.shape[:2]
        return encode_predictions(result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(),
                                  width, height, self.pipeline["palm_confidence"])

    def close(self):pass


def main(args):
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
    args = parser.parse_args()
    if args.model_dir:
        args.weights = args.model_dir / "classifier.pt";args.pose_weights = args.model_dir / "pose.pt"
    if not args.weights.is_file() or not args.pose_weights.is_file() or not 0 < args.conf <= 1 or not 0 < args.sample_ms <= 500:
        parser.error("Require local pose/classifier weights and valid confidence/sample interval")
    if args.headless and not args.video:parser.error("--headless requires --video")
    main(args)
