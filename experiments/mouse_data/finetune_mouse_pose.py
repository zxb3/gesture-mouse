"""Adapt hand pose on inner splits drawn only from reviewed mouse TRAIN recordings."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def train(args):
    metadata = json.loads((args.data / "dataset.json").read_text())
    if metadata["status"] != "complete" or not metadata["pose_export"]["enabled"]:
        raise ValueError("Require a completed --export-pose dataset")
    if sha256(args.data / "pose/samples.jsonl") != metadata["pose_export"]["samples_sha256"]:
        raise ValueError("Pose sample manifest checksum mismatch")
    rows = [json.loads(line) for line in (args.data / "pose/samples.jsonl").read_text().splitlines()]
    owners = {}
    for row in rows:
        if row["outer_split"] != "train":raise ValueError("Outer action validation cannot enter pose adaptation")
        for key in ("image", "label"):
            path = (args.data / row[key]).resolve()
            if not path.is_relative_to((args.data / "pose").resolve()) or sha256(path) != row[key + "_sha256"]:
                raise ValueError("Pose image/label path or checksum mismatch")
        if owners.setdefault(row["group"], row["inner_split"]) != row["inner_split"]:
            raise ValueError("Pose inner split group leakage")
    if set(owners.values()) != {"train", "val"}:raise ValueError("Need both inner pose splits")
    if args.output.exists():raise FileExistsError("Choose a new pose run directory")
    # Regenerate portable lists from the verified manifest; do not trust stale absolute paths after copying to a server.
    for split in ("train", "val"):
        (args.data / f"pose/verified_{split}.txt").write_text("".join(str((args.data / row["image"]).resolve()) + "\n"
                    for row in rows if row["inner_split"] == split))
    verified_yaml = args.data / "pose/verified.yaml"
    verified_yaml.write_text(f"path: {json.dumps(str((args.data / 'pose').resolve()))}\ntrain: verified_train.txt\nval: verified_val.txt\n"
        "kpt_shape: [21, 3]\nflip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]\nnames: {0: hand}\n")
    from ultralytics import YOLO
    model = YOLO(str(args.weights), task="pose")
    if list(model.model.kpt_shape) != [21, 3]:raise ValueError("Require 21-point hand pose initialization")
    model.train(data=str(verified_yaml.resolve()), epochs=args.epochs, imgsz=640,
                batch=args.batch, workers=0, device=args.device, seed=args.seed, deterministic=True,
                optimizer="AdamW", lr0=args.lr, lrf=.1, cos_lr=True, weight_decay=.0005,
                patience=0, amp=False, warmup_epochs=1, degrees=10, translate=.05, scale=.2,
                fliplr=.5, mosaic=0, project=str(args.output.parent.resolve()), name=args.output.name,
                exist_ok=False, plots=False)
    best = args.output / "weights/best.pt"
    (args.output / "mouse_pose_result.json").write_text(json.dumps({"status": "complete",
        "initial_weights_sha256": sha256(args.weights), "checkpoint_sha256": sha256(best),
        "dataset_sha256": sha256(args.data / "dataset.json"), "outer_action_val_used_for_pose": False,
        "annotation_type": "MediaPipe pseudo-labels", "test_opened": False,
        "next_step": "Regenerate student action features with --pose-weights before training TCN"}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True);parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo_pose_domain/pose.pt"))
    parser.add_argument("--epochs", type=int, default=15);parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0002);parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0:parser.error("Invalid training parameters")
    train(args)
