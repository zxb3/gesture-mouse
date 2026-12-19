"""Audit the official Hand Keypoints ZIP and create reproducible clean lists."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import zipfile

from PIL import Image
import yaml

from ipn_data import sha256

SOURCE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip"


def validate_label(text):
    annotations = []
    for line in text.splitlines():
        if not line.strip():continue
        values = [float(value) for value in line.split()]
        if len(values) != 68 or not all(math.isfinite(v) for v in values) or values[0] != 0:
            raise ValueError("Require class + box + 21 (x,y,visibility) triples")
        if not all(0 <= v <= 1 for v in values[1:5]) or min(values[3:5]) <= 0:
            raise ValueError("Invalid normalized hand bounding box")
        for x, y, visible in zip(values[5::3], values[6::3], values[7::3]):
            if not (0 <= x <= 1 and 0 <= y <= 1 and visible in (0, 1, 2)):
                raise ValueError("Invalid keypoint coordinate or visibility")
        annotations.append(tuple(round(v, 7) for v in values))
    if not annotations:raise ValueError("Expected at least one hand annotation")
    return sorted(annotations)


def unpack(archive, output):
    root = output.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (root / member.filename).resolve()
            if root not in target.parents or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe dataset ZIP member")
            if member.is_dir():target.mkdir(parents=True, exist_ok=True);continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)


def prepare(archive, output):
    if output.exists():raise FileExistsError("Choose a fresh immutable prepared dataset")
    output.mkdir(parents=True)
    raw = output / "raw"
    unpack(archive, raw)
    candidates = [folder.parent for folder in raw.rglob("images")
                  if (folder / "train").is_dir() and (folder / "val").is_dir()]
    if len(candidates) != 1:raise ValueError("Unexpected Hand Keypoints archive layout")
    dataset = candidates[0]
    groups, invalid, raw_counts = defaultdict(list), [], {}
    for split in ("train", "val"):
        images = sorted(p for p in (dataset / "images" / split).rglob("*")
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        raw_counts[split] = len(images)
        for image in images:
            label = dataset / "labels" / split / image.relative_to(dataset / "images" / split).with_suffix(".txt")
            try:
                annotations = validate_label(label.read_text())
                with Image.open(image) as picture:
                    if min(picture.size) < 10:raise ValueError("Image too small")
                    picture.verify()
                groups[sha256(image)].append({"split": split, "image": image, "annotations": annotations})
            except (OSError, ValueError) as error:
                invalid.append({"image": str(image.relative_to(raw)), "reason": str(error)})
    selected, duplicates, conflicts = {"train": [], "val": []}, [], []
    for digest, copies in sorted(groups.items()):
        if any(row["annotations"] != copies[0]["annotations"] for row in copies):
            conflicts.append({"sha256": digest, "images": [str(row["image"].relative_to(raw)) for row in copies]})
            continue
        # Exact duplicates are grouped. Preserve validation ownership across splits.
        chosen = min(copies, key=lambda row: (row["split"] != "val", str(row["image"])))
        selected[chosen["split"]].append(chosen["image"].resolve())
        if len(copies) > 1:
            duplicates.append({"sha256": digest, "copies": len(copies), "chosen_split": chosen["split"]})
    if min(raw_counts.values()) == 0 or min(len(v) for v in selected.values()) == 0:
        raise ValueError("Empty pose split")
    if len(invalid) > .05 * sum(raw_counts.values()):
        raise ValueError("More than 5% invalid annotations; investigate before training")
    lists = output / "lists";lists.mkdir()
    for split, images in selected.items():
        (lists / f"{split}.txt").write_text("".join(str(p) + "\n" for p in sorted(images)))
    config = {"path": str(output.resolve()), "train": "lists/train.txt", "val": "lists/val.txt",
              "kpt_shape": [21, 3], "flip_idx": list(range(21)), "names": {0: "hand"}}
    (output / "hand_pose.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    audit = {"source": SOURCE, "archive_sha256": sha256(archive), "archive_bytes": archive.stat().st_size,
             "annotation_origin": "MediaPipe predictions, not manually verified joint ground truth",
             "license": "CC-BY-NC-SA-4.0, per official dataset documentation",
             "raw_counts": raw_counts, "clean_counts": {split: len(items) for split, items in selected.items()},
             "split_protocol": "official image split, exact-image hash dedup; no subject-disjoint claim",
             "duplicate_groups": duplicates, "conflicting_duplicate_groups": conflicts, "invalid": invalid,
             "lists_sha256": {split: sha256(lists / f"{split}.txt") for split in selected},
             "kpt_shape": [21, 3], "third_channel": "visibility, NOT depth"}
    (output / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: audit[k] for k in ("archive_sha256", "raw_counts", "clean_counts")}), flush=True)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
