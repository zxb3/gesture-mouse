"""Bounded personal-camera pose adaptation with frozen reference labels and replay."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(weights, samples, root, output, split, device=0):
    from ultralytics import YOLO
    model = YOLO(str(weights), task="pose")
    rows = []
    for row in samples:
        if row["split"] != split:continue
        image = cv2.imread(str(root / "data/images/webcam" / row["name"]))
        target = np.asarray(row["reference"], np.float64)
        result = model.predict(image, imgsz=640, conf=.25, device=device, max_det=4,
                               agnostic_nms=True, verbose=False)[0]
        xy = result.keypoints.xy.cpu().numpy()
        if len(xy):
            index = np.argmin(np.linalg.norm(xy[:, 0] - target[0], axis=1))
            errors = np.linalg.norm(xy[index] - target, axis=1)
            rows.append({"name": row["name"], "detected": True, "mean_error_pixels": float(errors.mean()),
                         "points": xy[index].tolist(), "reference_error_pixels": errors.tolist()})
        else:rows.append({"name": row["name"], "detected": False, "mean_error_pixels": None})
    matched = [r["mean_error_pixels"] for r in rows if r["detected"]]
    result = {"split": split, "images": len(rows), "detected": len(matched),
              "mean_reference_error_pixels": float(np.mean(matched)) if matched else None,
              "scope": "offline teacher agreement on held-out personal pose blocks; not manual joint ground truth",
              "weights_sha256": digest(weights), "samples": rows}
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(args):
    from ultralytics import YOLO
    root = Path.cwd()
    plan = json.loads((root / "plan.json").read_text())
    samples = json.loads((root / "data/samples.json").read_text())
    assert digest(root / "initial_pose.pt") == plan["initial_pose_sha256"]
    train_names = {r["name"] for r in samples if r["split"] == "train"}
    val_names = {r["name"] for r in samples if r["split"] == "val"}
    assert train_names and val_names and not train_names & val_names
    assert not {r["group"] for r in samples if r["split"] == "train"} & {r["group"] for r in samples if r["split"] == "val"}
    for row in samples:
        assert digest(root / "data/images/webcam" / row["name"]) == row["image_sha256"]
    baseline = Path.home() / "dl/final_lab/gesture_mouse_pose_domain_20261201"
    source = [Path(s) for s in (baseline / "data/domain/lists/train.txt").read_text().splitlines() if s]
    target_source = [p for p in source if "/data/domain/images/train/" in str(p)]
    public_source = [p for p in source if p not in target_source]
    rank = lambda p: hashlib.sha256(("webcam-replay42:" + str(p)).encode()).hexdigest()
    replay = sorted(target_source, key=rank)[:256] + sorted(public_source, key=rank)[:256]
    assert len(replay) == 512 and all(p.is_file() for p in replay)
    train = [root / "data/images/webcam" / name for name in sorted(train_names)] * 16 + replay
    val = [root / "data/images/webcam" / name for name in sorted(val_names)]
    (root / "data/train.txt").write_text("".join(str(p) + "\n" for p in train))
    (root / "data/val.txt").write_text("".join(str(p) + "\n" for p in val))
    config = {"path": str(root / "data"), "train": "train.txt", "val": "val.txt",
              "kpt_shape": [21, 3], "flip_idx": list(range(21)), "names": {0: "hand"}}
    data = root / "data/hand_pose.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False))
    (root / "dataset.json").write_text(json.dumps({"webcam_train": len(train_names), "webcam_val": len(val_names),
        "replay_images": len(replay), "target_repeat": 16, "train_entries": len(train),
        "test_opened": False, "label_source": "frozen offline MediaPipe; visually audited, not manually corrected joints"}, indent=2))
    before = evaluate(root / "initial_pose.pt", samples, root, root / "before.json", "val")
    print(json.dumps({"stage": "baseline", **{k:v for k,v in before.items() if k != "samples"}}), flush=True)
    model = YOLO(str(root / "initial_pose.pt"), task="pose")
    model.train(data=str(data), epochs=20, imgsz=640, batch=16, workers=4, device=0,
                freeze=10, seed=42, deterministic=True, optimizer="AdamW", lr0=.0001,
                lrf=.1, cos_lr=True, weight_decay=.0005, patience=6, amp=False, warmup_epochs=1,
                degrees=5, translate=.05, scale=.15, fliplr=.5, mosaic=0,
                project=str(root / "runs"), name="pose_webcam", exist_ok=False, plots=False)
    best = root / "runs/pose_webcam/weights/best.pt"
    after = evaluate(best, samples, root, root / "after.json", "val")
    train_result = evaluate(best, samples, root, root / "train_fit.json", "train")
    finger_errors = {
        name: {stage: float(np.mean([np.asarray(row["reference_error_pixels"])[list(joints)].mean()
                                     for row in report["samples"] if row["detected"]]))
               for stage, report in [("before", before), ("after", after)]}
        for name, joints in [("index", range(5, 9)), ("middle", range(9, 13))]}
    improved = (after["detected"] == before["detected"] == len(val)
                and after["mean_reference_error_pixels"] < before["mean_reference_error_pixels"] * .9
                and all(values["after"] <= values["before"] for values in finger_errors.values()))
    result = {"status": "complete", "heldout_reference_improved": improved,
              "before_mean_pixels": before["mean_reference_error_pixels"],
              "after_mean_pixels": after["mean_reference_error_pixels"],
              "train_mean_pixels": train_result["mean_reference_error_pixels"],
              "finger_reference_errors": finger_errors,
              "weights_sha256": digest(best), "pose_weights": str(best),
              "requires_new_tcn_feature_cache": True, "system_input_sent": False,
              "scope": "personal calibration pilot, 11 train and 5 held-out images; not generalization evidence"}
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":main(argparse.Namespace())
