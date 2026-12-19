"""Private qualitative check on fixed official pose-validation images; no accuracy claim."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from audit_landmarks import EDGES
from demo_yolo_pose import YOLOPoseExtractor
from ipn_data import sha256


def draw(image, hands, title):
    image = image.copy();h, w = image.shape[:2]
    for points in hands:
        xy = [(round(x * w), round(y * h)) for x, y in points]
        for a, b in EDGES:cv2.line(image, xy[a], xy[b], (30, 220, 30), 1, cv2.LINE_AA)
        for point in xy:cv2.circle(image, point, 2, (0, 20, 255), -1)
    image = cv2.resize(image, (224, 224))
    header = np.full((32, 224, 3), 25, np.uint8)
    cv2.putText(header, title, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1)
    return np.concatenate((header, image))


def compare(args):
    torch.set_num_threads(4)
    metadata = json.loads((args.images / "annotations.json").read_text())
    base = json.loads(Path("models/yolo_pose_domain/model_card.json").read_text())["configuration"]["landmark_estimator"]
    sources = [("Initial public pose", Path("models/yolo_pose_experimental/pose.pt")),
               ("Prior IPN adapted", Path("models/yolo_pose_domain/pose.pt")),
               ("FreiHAND stage", args.results / "runs/pose_freihand/weights/best.pt"),
               ("FreiHAND + IPN", args.results / "runs/pose_domain/weights/best.pt")]
    models = [(name, YOLOPoseExtractor(path, dict(base, model_sha256=sha256(path)), "cpu")) for name, path in sources]
    cells, evidence = [], []
    try:
        for row in metadata["samples"][:6]:
            path = args.images / row["image"]
            if sha256(path) != row["image_sha256"]:raise ValueError("Official inspection sample changed")
            image = cv2.imread(str(path));h, w = image.shape[:2]
            gt = np.asarray(row["uv"]) / [w, h]
            columns = [draw(image, [gt], f"Official GT / {row['unique_sample_id']}")]
            item = {"image": row["image"], "unique_sample_id": row["unique_sample_id"], "predictions": {}}
            for name, model in models:
                features, points = model.process(image)
                hands = [p[:, :2] for p, mask in zip(points, features[:, -1]) if mask]
                columns.append(draw(image, hands, name + (" / missing" if not hands else "")))
                item["predictions"][name] = {"hands": len(hands), "xy": [hand.tolist() for hand in hands]}
            cells.append(np.concatenate(columns, axis=1));evidence.append(item)
    finally:
        for _, model in models:model.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.concatenate(cells), [cv2.IMWRITE_JPEG_QUALITY, 94])
    result = {"purpose": "qualitative inspection only; first six fixed hash-selected official pose-validation cases",
              "source_annotation_sha256": sha256(args.images / "annotations.json"),
              "model_sha256": {name: sha256(path) for name, path in sources}, "rows": evidence,
              "mediapipe_imported": "mediapipe" in sys.modules, "accuracy_claimed": False,
              "image_redistributed_in_git": False}
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    if result["mediapipe_imported"]:raise RuntimeError("Unexpected MediaPipe import")
    print(json.dumps({"output": str(args.output), "cases": len(cells), "mediapipe_imported": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/ipn/freihand_trial"))
    parser.add_argument("--images", type=Path, default=Path("output/freihand_val_inspection"))
    parser.add_argument("--output", type=Path, default=Path("output/freihand_pose_comparison.jpg"))
    compare(parser.parse_args())
