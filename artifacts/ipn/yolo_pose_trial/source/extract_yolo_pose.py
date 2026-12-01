"""Cache frozen YOLO-Pose predictions on IPN train/val; no MediaPipe dependency."""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import time

import cv2
import numpy as np

from ipn_data import sha256
from landmark_features import fingerprint, read_manifest
from yolo_pose_features import encode_predictions


def build(args):
    from ultralytics import YOLO
    if args.output.exists():raise FileExistsError("Choose a fresh pose cache")
    rows = [row for row in read_manifest(args.manifest) if row["split"] in ("train", "val")]
    keys = sorted({(row["video"], index) for row in rows for index in row["frame_indices"]})
    model = YOLO(str(args.weights), task="pose")
    if list(model.model.kpt_shape) != [21, 3]:raise ValueError("Require a 21-point hand model, not COCO human pose")
    pipeline = {"estimator": "fine-tuned YOLO11n-Pose", "ultralytics": importlib.metadata.version("ultralytics"),
                "manifest_sha256": sha256(args.manifest), "model_sha256": sha256(args.weights),
                "feature_code_sha256": sha256(Path(__file__).with_name("landmark_features.py")),
                "adapter_code_sha256": sha256(Path(__file__).with_name("yolo_pose_features.py")),
                "extract_code_sha256": sha256(Path(__file__)), "imgsz": args.imgsz,
                "box_confidence": args.conf, "palm_confidence": args.palm_confidence,
                "coordinate_mode": "2D XY only; all z entries explicitly zero; third YOLO channel is confidence",
                "hand_selection": "up to two valid score-ranked hands; label-independent",
                "missing": "zero features; retain all clips", "feature_dimensions": 72}
    metadata = {"status": "building", "audit_only": False, "pipeline": pipeline,
                "pipeline_sha256": fingerprint(pipeline), "frames_expected": len(keys),
                "splits": ["train", "val"], "test_opened": False}
    args.output.mkdir(parents=True)
    meta_path = args.output / "landmark_manifest.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    features, points, sizes, counts = [], [], [], Counter()
    started = time.monotonic()
    for offset in range(0, len(keys), args.batch):
        batch = keys[offset:offset + args.batch]
        images = [cv2.imread(str(args.frames / video / f"{video}_{index:06d}.jpg")) for video, index in batch]
        if any(image is None for image in images):raise ValueError("Missing required IPN frame")
        results = model.predict(images, imgsz=args.imgsz, conf=args.conf, device=args.device,
                                batch=args.batch, max_det=4, agnostic_nms=True, verbose=False)
        for image, result in zip(images, results):
            height, width = image.shape[:2]
            xy = result.keypoints.xy.cpu().numpy()
            confidence = result.keypoints.conf.cpu().numpy()
            encoded, predicted = encode_predictions(xy, confidence, width, height, args.palm_confidence)
            features.append(encoded);points.append(predicted);sizes.append((width, height))
            counts[str(int(encoded[:, -1].sum()))] += 1
        if offset % (args.batch * 16) == 0:
            print(json.dumps({"frames": offset + len(batch), "total": len(keys), "hand_counts": counts,
                              "elapsed_seconds": time.monotonic() - started}), flush=True)
    np.savez_compressed(args.output / "landmarks.npz", features=np.stack(features), points=np.stack(points),
                        sizes=np.asarray(sizes), videos=np.asarray([k[0] for k in keys]),
                        frames=np.asarray([k[1] for k in keys]))
    metadata.update(status="complete", frames=len(keys), hand_counts=counts,
                    data_sha256=sha256(args.output / "landmarks.npz"),
                    elapsed_seconds=time.monotonic() - started)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True);parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True);parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640);parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--conf", type=float, default=.25);parser.add_argument("--palm-confidence", type=float, default=.25)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch < 1 or args.imgsz < 32 or not 0 < args.conf <= 1 or not 0 < args.palm_confidence <= 1:
        parser.error("Invalid extraction configuration")
    build(args)
