"""Adapt pose on IPN TRAIN participants only, with frozen MP XY pseudo labels."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from ipn_data import LABELS, sha256
from landmark_features import load_cache, read_manifest


def rank(text):return hashlib.sha256(("pose-domain-42:" + text).encode()).hexdigest()


def hand_label(points, mask, margin=.05):
    if not mask:return None
    xy = np.asarray(points)[:, :2]
    inside = ((xy >= 0) & (xy <= 1)).all(1)
    if not np.isfinite(xy).all() or inside.sum() < 17:return None
    low, high = xy[inside].min(0), xy[inside].max(0)
    span = high - low
    low, high = np.maximum(0, low - margin * span), np.minimum(1, high + margin * span)
    if min(high - low) < .02:return None
    values = [0., *((low + high) / 2), *(high - low)]
    for point, visible in zip(xy, inside):
        values.extend([*np.clip(point, 0, 1), 2. if visible else 0.])
    return " ".join(f"{float(value):.8g}" for value in values)


def prepare(args):
    if args.output.exists():raise FileExistsError("Choose a new domain-adaptation dataset")
    all_rows = read_manifest(args.manifest)
    rows = [row for row in all_rows if row["split"] == "train"]
    groups = sorted({row["group"] for row in rows}, key=rank)
    inner_val = set(groups[:max(1, round(.2 * len(groups)))])
    outer_val = {row["group"] for row in all_rows if row["split"] == "val"}
    assert not set(groups) & outer_val
    metadata, data, lookup = load_cache(args.cache, sha256(args.manifest))
    points, features = data["points"], data["features"]
    pool = {split: {label: {} for label in LABELS} for split in ("train", "val")}
    skipped = Counter()
    for row in rows:
        split = "val" if row["group"] in inner_val else "train"
        frames = row["frame_indices"]
        for index in set((frames[0], frames[len(frames) // 2], frames[-1])):
            key = row["video"], index
            position = lookup[key]
            annotations = [hand_label(p, mask) for p, mask in zip(points[position], features[position, :, -1])]
            annotations = [line for line in annotations if line]
            if not annotations:
                skipped["no_valid_pose_not_assumed_negative"] += 1;continue
            pool[split][row["label"]][key] = annotations
    selected = {"train": [], "val": []}
    for split, cap in (("train", 256), ("val", 64)):
        for label in LABELS:
            keys = sorted(pool[split][label], key=lambda key: rank(f"{label}:{key[0]}:{key[1]}"))[:cap]
            for key in keys:selected[split].append((key, label, pool[split][label][key]))
    if min(len(items) for items in selected.values()) < 100:raise ValueError("Insufficient valid pose samples")
    args.output.mkdir(parents=True)
    list_dir = args.output / "lists";list_dir.mkdir()
    counts, manifests = {}, {}
    for split, items in selected.items():
        image_dir = args.output / "images" / split;image_dir.mkdir(parents=True)
        label_dir = args.output / "labels" / split;label_dir.mkdir(parents=True)
        paths, manifest = [], []
        for (video, index), label, annotations in items:
            name = f"{video}_{index:06d}"
            destination = image_dir / f"{name}.jpg"
            shutil.copyfile(args.frames / video / f"{name}.jpg", destination)
            (label_dir / f"{name}.txt").write_text("\n".join(annotations) + "\n")
            paths.append(destination.resolve())
            manifest.append({"video": video, "frame": index, "action_for_sampling_only": label})
        counts[split] = dict(Counter(item[1] for item in items))
        manifests[split] = manifest
        if split == "train":
            public = [Path(line) for line in args.public_list.read_text().splitlines() if line]
            replay = sorted(public, key=lambda p: rank(p.name))[:2048]
            paths.extend(replay)
        (list_dir / f"{split}.txt").write_text("".join(str(p) + "\n" for p in paths))
    config = {"path": str(args.output.resolve()), "train": "lists/train.txt", "val": "lists/val.txt",
              "kpt_shape": [21, 3], "flip_idx": list(range(21)), "names": {0: "hand"}}
    (args.output / "hand_pose.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    report = {"purpose": "pose domain adaptation from frozen pseudo labels, not manual keypoint truth",
              "action_manifest_sha256": sha256(args.manifest), "teacher_cache_sha256": metadata["data_sha256"],
              "teacher_pipeline_sha256": metadata["pipeline_sha256"], "test_opened": False,
              "outer_action_validation_used_for_pose_training_or_selection": False,
              "pose_train_groups": sorted(set(groups) - inner_val), "pose_val_groups": sorted(inner_val),
              "outer_action_val_groups": sorted(outer_val), "per_action_counts": counts,
              "ipn_pose_counts": {split: len(items) for split, items in selected.items()},
              "public_replay_images": len(replay), "skipped": dict(skipped), "selected_frames": manifests,
              "sampling": "fixed-hash cap 256/64 per class; first/middle/last; only original TRAIN participants",
              "negative_policy": "no MP detection is not treated as confirmed background",
              "prepare_code_sha256": sha256(Path(__file__))}
    (args.output / "domain_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"ipn_pose_counts": report["ipn_pose_counts"], "public_replay": len(replay),
                      "inner_train_groups": len(report["pose_train_groups"]), "inner_val_groups": len(inner_val)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache", "frames", "public-list", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(parser.parse_args())
