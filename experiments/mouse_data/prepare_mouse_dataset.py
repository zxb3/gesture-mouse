"""Build reviewed mouse clips using student pose features; export TRAIN-only pose data."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ipn_data import sha256
from landmark_features import fingerprint
from mouse_pseudo import LABELS, causal_indices, hand_angles
from review_mouse import decisions, load_annotation


def plan_sessions(root, split_unit="person"):
    if split_unit not in ("person", "session"):raise ValueError("Unknown split unit")
    groups, videos, plans = {}, {}, []
    for path in sorted(Path(root).rglob("session.json")):
        metadata = json.loads(path.read_text())
        # Never decode, annotate, review, or extract TEST sessions during training preparation.
        if metadata.get("split") == "test":continue
        folder = path.parent
        metadata, timing, video, annotation, candidates = load_annotation(folder)
        identity = metadata["person"] if split_unit == "person" else metadata["person"] + "/" + metadata["session"]
        split = metadata["split"]
        if groups.setdefault(identity, split) != split:
            raise ValueError("Split leakage: the same " + split_unit + " occurs in train and val")
        if videos.setdefault(metadata["video_sha256"], split) != split:
            raise ValueError("Split leakage: identical videos occur in train and val")
        reviewed = decisions(folder, candidates)
        accepted = [(row, reviewed[row["candidate_id"]]) for row in candidates
                    if row["candidate_id"] in reviewed and reviewed[row["candidate_id"]]["decision"] == "accept"]
        if accepted:
            plans.append({"folder": folder, "metadata": metadata, "timing": timing, "video": video,
                          "annotation": annotation, "accepted": accepted, "group": identity})
    if not plans:raise ValueError("No manually accepted clips; run experiments/legacy_pipeline/review_mouse.py first")
    return plans


def pose_label(points, width, height):
    if hand_angles(points, width, height) is None:return None
    inside = ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(axis=1)
    xy = np.clip(points[:, :2], 0, 1)
    low, high = xy.min(axis=0), xy.max(axis=0)
    padding = .05 * (high - low)
    low, high = np.maximum(0, low - padding), np.minimum(1, high + padding)
    size = high - low
    if min(size) < .02:return None
    center = (low + high) / 2
    joints = np.column_stack((xy, np.where(inside, 2, 0))).ravel()
    return " ".join(f"{v:.8g}" for v in [0, *center, *size, *joints]) + "\n"


def prepare(args):
    if args.output.exists():raise FileExistsError("Choose a new dataset directory")
    plans = plan_sessions(args.sessions, args.split_unit)
    for split in ("train", "val"):
        counts = Counter(review["label"] for plan in plans if plan["metadata"]["split"] == split
                         for _, review in plan["accepted"])
        if set(counts) != set(LABELS):
            raise ValueError(f"Require all four reviewed labels in {split}; found {dict(counts)}")
    train_groups = sorted({plan["group"] for plan in plans if plan["metadata"]["split"] == "train"},
                          key=lambda group: fingerprint({"seed": 42, "group": group}))
    if args.export_pose and len(train_groups) < 2:
        raise ValueError("TRAIN-only pose export needs >=2 training groups for its inner split")
    inner_val = set(train_groups[:max(1, len(train_groups) // 5)]) if args.export_pose else set()
    from demo_yolo_pose import YOLOPoseExtractor
    card = json.loads((args.model_dir / "model_card.json").read_text())
    pipeline = dict(card["configuration"]["landmark_estimator"])
    pose_weights = args.pose_weights or args.model_dir / "pose.pt"
    if args.pose_weights:
        pipeline["model_sha256"] = sha256(pose_weights)
    extractor = YOLOPoseExtractor(pose_weights, pipeline, args.device)
    args.output.mkdir(parents=True)
    features, targets, splits, rows, pose_rows = [], [], [], [], []
    image_owners = {}
    try:
        for plan in plans:
            folder, metadata = plan["folder"], plan["metadata"]
            times = np.asarray([row["seconds"] for row in plan["timing"]])
            selected = [causal_indices(times, candidate["end_seconds"]) for candidate, _ in plan["accepted"]]
            needed = set(np.concatenate(selected).tolist())
            with np.load(folder / "teacher_points.npz", allow_pickle=False) as teacher_cache:
                teacher = teacher_cache["points"]
            frame_rows = [json.loads(line) for line in (folder / "teacher_frames.jsonl").read_text().splitlines()]
            cache = {}
            capture = cv2.VideoCapture(str(plan["video"]))
            try:
                for index in range(metadata["frames"]):
                    ok, image = capture.read()
                    if not ok:raise OSError("Frame decode failed during student extraction")
                    if index not in needed:continue
                    h, w = image.shape[:2]
                    pixel_sha = fingerprint({"shape": list(image.shape), "pixels_sha": hashlib.sha256(image.tobytes()).hexdigest()})
                    if image_owners.setdefault(pixel_sha, metadata["split"]) != metadata["split"]:
                        raise ValueError("Split leakage: an identical decoded frame occurs across train/val")
                    cache[index] = extractor.process(image)[0]
                    if args.export_pose and metadata["split"] == "train" and frame_rows[index]["valid_single_hand"]:
                        label = pose_label(teacher[index, 0], w, h)
                        if label:
                            part = "val" if plan["group"] in inner_val else "train"
                            name = fingerprint({"video": metadata["video_sha256"], "frame": index})[:24]
                            image_path = args.output / "pose/images" / part / (name + ".jpg")
                            label_path = args.output / "pose/labels" / part / (name + ".txt")
                            image_path.parent.mkdir(parents=True, exist_ok=True);label_path.parent.mkdir(parents=True, exist_ok=True)
                            if not cv2.imwrite(str(image_path), image):raise OSError("Pose image write failed")
                            label_path.write_text(label)
                            pose_rows.append({"image": str(image_path.relative_to(args.output)), "group": plan["group"],
                                              "label": str(label_path.relative_to(args.output)), "image_sha256": sha256(image_path),
                                              "label_sha256": sha256(label_path),
                                              "inner_split": part, "outer_split": "train", "frame": index,
                                              "video_sha256": metadata["video_sha256"], "annotation_sha256": sha256(folder / "annotation.json")})
            finally:
                capture.release()
            for (candidate, review), indices in zip(plan["accepted"], selected):
                features.append(np.stack([cache[int(i)] for i in indices]))
                targets.append(LABELS.index(review["label"]));splits.append(metadata["split"])
                rows.append({"candidate_id": candidate["candidate_id"], "label": review["label"], "split": metadata["split"],
                             "person": metadata["person"], "session": metadata["session"], "group": plan["group"],
                             "video_sha256": metadata["video_sha256"], "annotation_sha256": sha256(folder / "annotation.json"),
                             "review_sha256": fingerprint(review), "frame_indices": indices.tolist(),
                             "sampled_seconds": times[indices].tolist(), "end_seconds": candidate["end_seconds"]})
    finally:
        extractor.close()
    np.savez_compressed(args.output / "clips.npz", features=np.asarray(features, np.float32),
                        targets=np.asarray(targets, np.int64), splits=np.asarray(splits))
    (args.output / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if args.export_pose:
        if {row["inner_split"] for row in pose_rows} != {"train", "val"}:
            raise ValueError("No valid teacher pose samples in one of the inner splits")
        (args.output / "pose/samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pose_rows))
        yaml = (f"path: {json.dumps(str((args.output / 'pose').resolve()))}\ntrain: images/train\nval: images/val\n"
                "kpt_shape: [21, 3]\nflip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]\nnames: {0: hand}\n")
        (args.output / "pose/hand.yaml").write_text(yaml)
    document = {"schema": "reviewed-mouse-clips-v1", "status": "complete", "labels": list(LABELS),
                "split_unit": args.split_unit, "split_scope": "held-out people" if args.split_unit == "person" else "held-out recordings; may share people",
                "clip_length": 16, "sample_ms": 100, "sampling": "fixed time; causal last observation; left padding",
                "input_features": "student YOLO XY predictions; no teacher coordinates fed to action training",
                "pose_pipeline": pipeline, "pose_pipeline_sha256": fingerprint(pipeline),
                "clips_sha256": sha256(args.output / "clips.npz"), "rows_sha256": sha256(args.output / "clips.jsonl"),
                "counts": {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in ("train", "val")},
                "pose_export": {"enabled": args.export_pose, "samples": len(pose_rows), "inner_val_groups": sorted(inner_val),
                                "samples_sha256": sha256(args.output / "pose/samples.jsonl") if args.export_pose else None,
                                "outer_action_val_used_for_pose": False, "annotation_type": "MediaPipe pseudo-labels; action reviewed, joints not manually corrected"},
                "preparation_code_sha256": sha256(Path(__file__)), "test_opened": False, "system_input_sent": False}
    (args.output / "dataset.json").write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, default=Path("data/mouse_sessions"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-unit", choices=("person", "session"), default="person")
    parser.add_argument("--model-dir", type=Path, default=Path("models/yolo_pose_domain"))
    parser.add_argument("--pose-weights", type=Path, help="Newly fine-tuned 21-point pose weights; regenerates student features")
    parser.add_argument("--device", default="cpu");parser.add_argument("--export-pose", action="store_true")
    prepare(parser.parse_args())
