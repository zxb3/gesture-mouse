"""Train classical classifiers on engineered finger features from calibration rounds."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from finger_ml_features import CLASSES, FRAME_FEATURES, TEMPORAL_FEATURES, frame_features, temporal_features
from train_finger_calibration import intervals


def load_round(folder):
    meta = json.loads((folder / "session.json").read_text())
    width, height = meta["width"], meta["height"]
    rows = [json.loads(line) for line in (folder / "teacher_frames.jsonl").read_text().splitlines()]
    with np.load(folder / "teacher_points.npz") as archive:
        points, times = archive["points"], archive["timestamps"]
    angles = np.asarray([[r["index_angle"], r["middle_angle"]] if r["index_angle"] is not None
                         else [np.nan, np.nan] for r in rows])
    _, states = intervals(times, angles)
    base = np.stack([frame_features(points[i, 0], width, height) if np.abs(points[i, 0]).sum() > 0
                     else np.zeros(FRAME_FEATURES, np.float32) for i in range(len(times))])
    features = temporal_features(base)
    labels = np.asarray([CLASSES.index(s) if s in CLASSES else -1 for s in states])
    return features, labels, states


def score(name, predictions, truth):
    accuracy = accuracy_score(truth, predictions)
    macro = f1_score(truth, predictions, average="macro", labels=[0, 1, 2, 3], zero_division=0)
    per_class = f1_score(truth, predictions, average=None, labels=[0, 1, 2, 3], zero_division=0)
    print(f"{name:18s} acc {accuracy:.4f} macro-F1 {macro:.4f} "
          f"F1 {dict(zip(CLASSES, np.round(per_class, 3)))}")
    print("   confusion:", confusion_matrix(truth, predictions, labels=[0, 1, 2, 3]).tolist())
    return {"accuracy": float(accuracy), "macro_f1": float(macro),
            "per_class_f1": {c: float(v) for c, v in zip(CLASSES, per_class)}}


def main(args):
    rounds = {}
    for folder in sorted(args.recordings.glob("round_*")):
        if (folder / "teacher_points.npz").exists() and (folder / "teacher_frames.jsonl").exists():
            rounds[folder.name] = load_round(folder)
    if len(rounds) < 2:
        raise ValueError("Need at least two recorded calibration rounds")
    names = list(rounds)
    print("rounds:", {name: int((rounds[name][1] >= 0).sum()) for name in names})

    train_names, held_name = names[:-1], names[-1]
    Xtr = np.concatenate([rounds[n][0] for n in train_names])
    ytr = np.concatenate([rounds[n][1] for n in train_names])
    ktr = ytr >= 0
    Xva, yva = rounds[held_name][0], rounds[held_name][1]
    kva = yva >= 0
    Xtr, ytr, Xva, yva = Xtr[ktr], ytr[ktr], Xva[kva], yva[kva]
    print(f"holdout {held_name}: train {len(ytr)} frames, test {len(yva)} frames")

    holdout = {}
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    forest = RandomForestClassifier(n_estimators=400, n_jobs=4, class_weight="balanced", random_state=0)
    for name, clf in (("logistic_regression", logistic), ("random_forest", forest)):
        clf.fit(Xtr, ytr)
        holdout[name] = score(name, clf.predict(Xva), yva)

    Xall = np.concatenate([rounds[n][0] for n in names])
    yall = np.concatenate([rounds[n][1] for n in names])
    kall = yall >= 0
    final = RandomForestClassifier(n_estimators=400, n_jobs=4, class_weight="balanced", random_state=0)
    final.fit(Xall[kall], yall[kall])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": final, "classes": CLASSES, "feature_dim": TEMPORAL_FEATURES}, args.output)
    report = {"model": str(args.output), "classifier": "RandomForestClassifier(n_estimators=400)",
              "classes": CLASSES, "frame_features": FRAME_FEATURES, "temporal_features": TEMPORAL_FEATURES,
              "sessions": names, "final_train_frames": int(kall.sum()),
              "holdout_session": held_name, "holdout_metrics": holdout,
              "labels": "MediaPipe index/middle PIP angles with 110/150 degree hysteresis (intervals)",
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "holdout_metrics"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path,
                        default=Path("runs/finger_calibration_20261205-182650/recordings"))
    parser.add_argument("--output", type=Path, default=Path("models/finger_ml_mediapipe/model.joblib"))
    main(parser.parse_args())
