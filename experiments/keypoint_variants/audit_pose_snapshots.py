"""Compare frozen pose models on raw snapshots; reference predictions are not ground truth."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from audit_landmarks import EDGES
from ipn_data import sha256


def audit(args):
    import mediapipe as mp
    from ultralytics import YOLO
    torch.set_num_threads(2)
    paths = sorted(args.snapshots.glob("*.png"))
    if not paths:raise ValueError("No raw PNG snapshots")
    args.output.mkdir(parents=True, exist_ok=True)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.teacher.resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=.6, min_hand_presence_confidence=.6)
    names = [Path(p).name for p in args.model_dirs]
    models = {name: YOLO(str(Path(folder) / "pose.pt"), task="pose")
              for name, folder in zip(names, args.model_dirs)}
    records = []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as teacher:
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:raise ValueError(f"Invalid raw image: {path}")
            h, w = image.shape[:2]
            reference = teacher.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                 data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            hands = [np.array([(p.x, p.y) for p in hand], np.float64) * [w, h]
                     for hand in reference.hand_landmarks]
            record = {"image": str(path.resolve()), "image_sha256": sha256(path), "size": [w, h],
                      "reference": None, "models": {}}
            if hands:
                target = max(hands, key=lambda p: float(np.prod(np.ptp(p, axis=0))))
                record["reference"] = target.tolist()
                diagonal = max(float(np.linalg.norm(np.ptp(target, axis=0))), 1.)
            else:target = None
            for name, model in models.items():
                result = model.predict(image, imgsz=640, conf=.25, device="cpu", max_det=4,
                                       agnostic_nms=True, verbose=False)[0]
                xy, confidence = result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy()
                row = {"detected_hands": len(xy), "points": None, "confidence": None}
                if len(xy):
                    index = int(np.argmin(np.linalg.norm(xy[:, 0] - target[0], axis=1))) if target is not None else 0
                    row.update(points=xy[index].tolist(), confidence=confidence[index].tolist())
                    if target is not None:
                        error = np.linalg.norm(xy[index] - target, axis=1)
                        row.update(reference_error_pixels=error.tolist(), mean_error_pixels=float(error.mean()),
                                   mean_error_hand_diagonal=float(error.mean() / diagonal),
                                   within_5pct_hand_diagonal=float((error <= .05 * diagonal).mean()))
                record["models"][name] = row
            records.append(record)
            print(json.dumps({"image": path.name, "reference_found": target is not None,
                              "errors": {name: row.get("mean_error_pixels")
                                         for name, row in record["models"].items()}}), flush=True)

    summary = {"scope": "same-frame disagreement against offline MediaPipe predictions, not human ground truth",
               "snapshot_count": len(records), "reference_detected": sum(r["reference"] is not None for r in records),
               "teacher_sha256": sha256(args.teacher), "models": {}}
    for name, folder in zip(names, args.model_dirs):
        matched = [r["models"][name] for r in records if "mean_error_pixels" in r["models"][name]]
        summary["models"][name] = {"weights_sha256": sha256(Path(folder) / "pose.pt"),
                                   "matched_images": len(matched),
                                   "mean_reference_error_pixels": float(np.mean([r["mean_error_pixels"] for r in matched])) if matched else None,
                                   "mean_reference_error_hand_diagonal": float(np.mean([r["mean_error_hand_diagonal"] for r in matched])) if matched else None}
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "samples.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    rows = []
    for offset in np.linspace(0, len(records)-1, min(6, len(records))).astype(int):
        r = records[offset]
        raw = cv2.imread(r["image"])
        target = np.asarray(r["reference"]) if r["reference"] else None
        h, w = raw.shape[:2]
        if target is not None:
            low, high = target.min(axis=0), target.max(axis=0)
            margin = .2 * max(high-low)
            x1, y1 = np.maximum(0, low-margin).astype(int)
            x2, y2 = np.minimum([w, h], high+margin).astype(int)
        else:x1, y1, x2, y2 = 0, 0, w, h
        panels = []
        for label, points in [("RAW", None), ("OFFLINE REFERENCE", target)] + [
                (name, np.asarray(r["models"][name]["points"]) if r["models"][name]["points"] else None) for name in names]:
            canvas = raw.copy()
            if points is not None:
                xy = np.round(points).astype(int)
                for a, b in EDGES:cv2.line(canvas, tuple(xy[a]), tuple(xy[b]), (40, 220, 40), 1, cv2.LINE_AA)
                for p in xy:cv2.circle(canvas, tuple(p), 2, (0, 20, 255), -1)
            canvas = cv2.resize(canvas[y1:y2, x1:x2], (240, 280))
            cv2.rectangle(canvas, (0, 0), (240, 38), (20, 20, 20), -1)
            cv2.putText(canvas, label.replace("yolo_pose_", ""), (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
            cv2.putText(canvas, f"sample {offset+1}", (4, 32), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
            panels.append(canvas)
        rows.append(np.concatenate(panels, axis=1))
    cv2.imwrite(str(args.output / "comparison.png"), np.concatenate(rows, axis=0))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshots", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--teacher", type=Path, default=Path("models/hand_landmarker.task"))
    p.add_argument("--model-dirs", nargs="+", default=["models/yolo_pose_domain", "models/yolo_pose_freihand", "models/yolo_pose_experimental"])
    audit(p.parse_args())
