"""Verify all exported image/label pairs and original TRAIN-only provenance."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from expand_ipn_pose import read_jsonl, write_json
from ipn_data import sha256
from landmark_features import read_manifest


def validate(root, original):
    audit = json.loads((root / "dataset_audit.json").read_text())
    rows = read_jsonl(root / "sample_manifest.jsonl")
    if len(rows) != audit["exported_images"] or sha256(root / "sample_manifest.jsonl") != audit["manifest_sha256"]:
        raise ValueError("Export manifest count or checksum mismatch")
    segments = {row["segment_id"]: row for row in read_manifest(original)}
    requested = read_jsonl(root / "requested_frames.jsonl")
    for row in requested:
        segment = segments[row["segment_id"]]
        if segment["split"] != "train" or row["action_label"] != segment["label"] or row["video"] != segment["video"]:
            raise ValueError("Frame/action provenance differs from original TRAIN annotations")
        if row["group"] != segment["group"] or not segment["start"] <= row["frame"] <= segment["end"]:
            raise ValueError("Participant or original inclusive frame boundaries changed")
    identities, group_owners, hashes = set(), {}, set()
    annotations = 0
    for row in rows:
        key = row["video"], row["frame"]
        if key in identities:raise ValueError("Duplicate selected frame")
        identities.add(key)
        if group_owners.setdefault(row["group"], row["pose_split"]) != row["pose_split"]:
            raise ValueError("Participant crosses pose partitions")
        image, label = root / row["image"], root / row["label_file"]
        if sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
            raise ValueError("Export image/label checksum mismatch")
        if row["image_sha256"] in hashes:raise ValueError("Exact-image duplicate survived export")
        hashes.add(row["image_sha256"])
        lines = label.read_text().splitlines()
        if len(lines) != len(row["hands"]) or not lines:raise ValueError("Hand count mismatch")
        for line in lines:
            values = np.asarray([float(value) for value in line.split()])
            if len(values) != 68 or not np.isfinite(values).all() or values[0] != 0:
                raise ValueError("Invalid 21-point hand label")
            joints = values[5:].reshape(21, 3)
            if np.any((values[1:5] < 0) | (values[1:5] > 1)) or np.any((joints[:, :2] < 0) | (joints[:, :2] > 1)):
                raise ValueError("Unnormalized box/point")
            if not set(joints[:, 2].tolist()) <= {0., 2.}:raise ValueError("Visibility is not an in-frame flag")
            annotations += 1
    for split in ("train", "val"):
        images = {p.stem for p in (root / "images" / split).glob("*.jpg")}
        labels = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        expected = {r["sample_id"] for r in rows if r["pose_split"] == split}
        if images != labels or images != expected:raise ValueError("Unpaired or unexpected image/label files")
    if set(group_owners) != set(audit["pose_train_groups"]) | set(audit["pose_val_groups"]):
        raise ValueError("A frozen participant group was lost")
    html = (root / "preview/index.html").read_text(encoding="utf-8")
    if shutil.which("node"):
        script = root / "preview/.syntax_check.js"
        script.write_text(html.split("<script>")[1].split("</script>")[0], encoding="utf-8")
        subprocess.run(["node", "--check", str(script)], check=True)
        script.unlink()
    result = {"status": "passed", "images_verified": len(rows), "hand_annotations_verified": annotations,
              "all_image_and_label_hashes_checked": True, "original_training_frame_provenance_checked": len(requested),
              "group_counts": dict(Counter(group_owners.values())), "exact_image_duplicates": 0,
              "offline_gallery_javascript_syntax_checked": bool(shutil.which("node")),
              "sample_manifest_sha256": audit["manifest_sha256"], "manual_keypoint_accuracy": "not_measured",
              "model_training_started": False, "validation_code_sha256": sha256(Path(__file__))}
    write_json(root / "validation.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/ipn_pose_expanded_20261201"))
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb_ready/clips.jsonl"))
    args = parser.parse_args()
    validate(args.dataset, args.manifest)
