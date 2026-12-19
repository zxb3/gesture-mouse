"""Train the finger-state classifier on predictions of the self-trained keypoint model."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from finger_ml_features import CLASSES, TEMPORAL_FEATURES, frame_features, temporal_features
from preview_hand_keypoints import load_model, predict_refined
from train_finger_calibration import intervals


def round_dataset(folder, model, stride, refine_factor, smooth_alpha, smooth_speed_gain, fast_pixels):
    meta = json.loads((folder / "session.json").read_text())
    width, height = meta["width"], meta["height"]
    rows = [json.loads(l) for l in (folder / "teacher_frames.jsonl").read_text().splitlines()]
    with np.load(folder / "teacher_points.npz") as archive:
        points, times = archive["points"], archive["timestamps"]
    angles = np.asarray([[r["index_angle"], r["middle_angle"]] if r["index_angle"] is not None
                         else [np.nan, np.nan] for r in rows])
    _, states = intervals(times, angles)
    wanted = [i for i in range(len(points)) if i % stride == 0 and rows[i]["valid_single_hand"]
              and np.abs(points[i, 0]).sum() > 0]
    labels = np.asarray([CLASSES.index(states[i]) if states[i] in CLASSES else -1 for i in wanted])
    want = set(wanted)
    preds, rejected = [], 0
    smoothed = None
    cap = cv2.VideoCapture(str(folder / "video.avi"))
    index = 0
    while len(preds) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if index in want:
            xy, _ = predict_refined(model, frame, refine_factor)
            if xy is None:
                rejected += 1
                smoothed = None
                preds.append(np.full((21, 2), np.nan, np.float32))
            else:
                smoothed = xy.copy() if smoothed is None or smoothed.shape != xy.shape else \
                    smooth_alpha * xy + (1 - smooth_alpha) * smoothed
                preds.append(smoothed.copy())
        index += 1
    cap.release()
    preds = np.stack(preds) / np.array([width, height], np.float32)
    base = []
    for k in range(len(preds)):
        if np.isfinite(preds[k]).all():
            hand = np.concatenate([preds[k], np.zeros((21, 1), np.float32)], axis=1)
            base.append(frame_features(hand, width, height))
        else:
            base.append(np.zeros(32, np.float32))
    features = temporal_features(np.stack(base))
    return features, labels, rejected, len(wanted)


def main(args):
    torch.set_num_threads(args.threads)
    model = load_model(args.weights)
    model.presence_threshold = args.presence_threshold
    folders = sorted(folder for folder in args.recordings.glob("round_*")
                     if (folder / "teacher_points.npz").exists() and (folder / "teacher_frames.jsonl").exists())
    if len(folders) < 3:
        raise ValueError("Need at least three recorded rounds")
    X, y, splits = [], [], []
    t0 = perf_counter()
    for folder in folders:
        is_val = folder == folders[-1]
        stride = args.stride_val if is_val else args.stride_train
        features, labels, rejected, total = round_dataset(
            folder, model, stride, args.refine_factor, args.smooth_alpha,
            args.smooth_speed_gain, args.fast_pixels)
        print(f"{folder.name}: frames {total} rejected {rejected} labeled {(labels >= 0).sum()} "
              f"states {Counter(CLASSES[v] for v in labels if v >= 0)}", flush=True)
        X.append(features)
        y.append(labels)
        splits += ["val" if is_val else "train"] * len(labels)
    X = np.concatenate(X)
    y = np.concatenate(y)
    splits = np.asarray(splits)
    train_mask = (splits == "train") & (y >= 0)
    val_mask = (splits == "val") & (y >= 0)
    classifier = RandomForestClassifier(n_estimators=60, n_jobs=1, class_weight="balanced", random_state=0)
    classifier.fit(X[train_mask], y[train_mask])
    prediction = classifier.predict(X[val_mask])
    truth = y[val_mask]
    metrics = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        "per_class_f1": dict(zip(CLASSES, map(float, f1_score(truth, prediction, average=None,
                                                               labels=[0, 1, 2, 3], zero_division=0)))),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=[0, 1, 2, 3]).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": classifier, "classes": CLASSES, "feature_dim": TEMPORAL_FEATURES}, args.output)
    report = {"model": str(args.output), "weights": str(args.weights), "classes": CLASSES,
              "classifier_type": "RandomForestClassifier(n_estimators=60)",
              "refine_factor": args.refine_factor, "smooth_alpha": args.smooth_alpha,
              "smooth_speed_gain": args.smooth_speed_gain, "fast_pixels": args.fast_pixels,
              "presence_threshold": args.presence_threshold, "sessions": [f.name for f in folders],
              "train_frames": int(train_mask.sum()), "val_frames": int(val_mask.sum()),
              "holdout_metrics": metrics, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(perf_counter() - t0, 1)}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("runs/finger_calibration_20261205-182650/recordings"))
    parser.add_argument("--weights", type=Path, default=Path("models/hand_keypoint_gesture/presence_xl.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/selfkeypoint_ml/model.joblib"))
    parser.add_argument("--refine-factor", type=float, default=2.2)
    parser.add_argument("--smooth-alpha", type=float, default=0.4)
    parser.add_argument("--smooth-speed-gain", type=float, default=0.5)
    parser.add_argument("--fast-pixels", type=float, default=30.0)
    parser.add_argument("--presence-threshold", type=float, default=0.999)
    parser.add_argument("--stride-train", type=int, default=3)
    parser.add_argument("--stride-val", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    main(parser.parse_args())
