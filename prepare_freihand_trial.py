"""Convert independent official FreiHAND annotations for a bounded hand-pose trial."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import cv2
import numpy as np

from fetch_freihand import FILES, atomic_json
from ipn_data import sha256

TRAIN_XYZ = "a81fa216a316cfeedd3d8fd3dc74f2bd935a5aeb01bdd09c3274a08efd69f57c"
TRAIN_K = "4489ebaabfdb699225e659a99477fd908575a895b4dab5ccc7f32c59dcc9035b"


def rank(value):return hashlib.sha256(("freihand-pilot-42:" + value).encode()).hexdigest()


def convert(xyz, camera, width, height):
    xyz, camera = np.asarray(xyz, np.float64), np.asarray(camera, np.float64)
    if xyz.shape != (21, 3) or camera.shape != (3, 3) or not np.isfinite(xyz).all() or not np.isfinite(camera).all():
        return None
    projected = xyz @ camera.T
    if np.any(projected[:, 2] <= 0):return None
    xy = projected[:, :2] / projected[:, 2:] / [width, height]
    inside = ((xy >= 0) & (xy <= 1)).all(1)
    if inside.sum() < 17:return None
    low, high = xy[inside].min(0), xy[inside].max(0)
    margin = .05 * (high - low)
    low, high = np.maximum(0, low - margin), np.minimum(1, high + margin)
    if min(high - low) < .02:return None
    values = [0., *((low + high) / 2), *(high - low)]
    for point, valid in zip(xy, inside):values.extend([*np.clip(point, 0, 1), 2. if valid else 0.])
    return " ".join(f"{float(value):.8g}" for value in values) + "\n"


def find_member(archive, suffix):
    names = [name for name in archive.namelist() if name == suffix or name.endswith("/" + suffix)]
    if len(names) != 1:raise ValueError("Ambiguous archive member: " + suffix)
    return names[0]


def prepare(args):
    if args.output.exists():raise FileExistsError("Choose a new immutable FreiHAND subset")
    args.output.mkdir(parents=True)
    records, source_records, counts, skipped = [], [], {}, Counter()
    seen_images = {}
    for split, filename, prefix, expected, count in (
        ("train", "FreiHAND_pub_v2.zip", "training", 32560, args.train_samples),
        ("val", "FreiHAND_pub_v2_eval.zip", "evaluation", 3960, args.val_samples)):
        path = args.archives / filename
        source = json.loads(path.with_suffix(".zip.source.json").read_text())
        if path.stat().st_size != FILES[filename] or sha256(path) != source["sha256"]:
            raise ValueError("Official ZIP checksum mismatch")
        source_records.append(source)
        accepted = 0
        with zipfile.ZipFile(path) as archive:
            xyz_bytes = archive.read(find_member(archive, prefix + "_xyz.json"))
            k_bytes = archive.read(find_member(archive, prefix + "_K.json"))
            if split == "train" and (hashlib.sha256(xyz_bytes).hexdigest() != TRAIN_XYZ or hashlib.sha256(k_bytes).hexdigest() != TRAIN_K):
                raise ValueError("Official train annotation differs from inspected version")
            xyz, cameras = json.loads(xyz_bytes), json.loads(k_bytes)
            if len(xyz) != expected or len(cameras) != expected:raise ValueError("Unexpected unique-sample count")
            identities = sorted(range(expected), key=lambda index: rank(f"{split}:{index}"))
            # Build the lookup once; repeatedly scanning 160k ZIP entries per image is prohibitively slow.
            names = {name.split(prefix + "/rgb/")[-1]: name for name in archive.namelist() if prefix + "/rgb/" in name and name.endswith(".jpg")}
            for identity in identities:
                if accepted >= count:break
                version = int(rank(f"version:{identity}")[:8], 16) % 4 if split == "train" else 0
                image_id = identity + 32560 * version if split == "train" else identity
                member = names.get(f"{image_id:08d}.jpg")
                if not member:raise ValueError("Selected official RGB member missing")
                raw = archive.read(member)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_images:
                    if seen_images[digest] != split:raise ValueError("Official split contains an exact-image duplicate")
                    skipped["duplicate_within_" + split] += 1;continue
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:raise ValueError("Official JPEG decode failed")
                h, w = image.shape[:2]
                annotation = convert(xyz[identity], cameras[identity], w, h)
                if annotation is None:
                    skipped["invalid_geometry_" + split] += 1;continue
                seen_images[digest] = split
                name = f"fh_{identity:05d}_v{version}"
                image_path, label_path = args.output / "images" / split / (name + ".jpg"), args.output / "labels" / split / (name + ".txt")
                image_path.parent.mkdir(parents=True, exist_ok=True);label_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(raw);label_path.write_text(annotation)
                records.append({"split": split, "source_split": prefix, "unique_sample_id": identity,
                                "version": version, "image_id": image_id, "archive_member": member,
                                "image": str(image_path.relative_to(args.output)), "image_sha256": digest,
                                "label": str(label_path.relative_to(args.output)), "label_sha256": sha256(label_path)})
                accepted += 1
        if accepted != count:raise ValueError("Insufficient valid samples for predeclared subset")
        counts[split] = accepted
    # Same 2048 original public TRAIN replay images used by the existing domain trial.
    replay = [Path(line) for line in args.replay_list.read_text().splitlines() if line][-2048:]
    if len(replay) != 2048 or any("hand_pose" not in path.parts for path in replay):
        raise ValueError("Expected the fixed original public replay portion of the domain list")
    replay_paths = []
    replay_records = []
    for index, path in enumerate(replay):
        label = Path(str(path).replace("/images/", "/labels/")).with_suffix(".txt")
        if not path.is_file() or not label.is_file():raise FileNotFoundError(path)
        digest = sha256(path)
        if seen_images.get(digest) == "val":raise ValueError("FreiHAND pose validation image appears in public TRAIN replay")
        target = args.output / "images/replay" / f"public_{index:04d}.jpg"
        target_label = args.output / "labels/replay" / f"public_{index:04d}.txt"
        target.parent.mkdir(parents=True, exist_ok=True);target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target);shutil.copyfile(label, target_label);replay_paths.append(target.resolve())
        replay_records.append({"source": str(path), "image_sha256": digest, "label_sha256": sha256(label)})
    lists = args.output / "lists";lists.mkdir()
    for split in ("train", "val"):
        paths = [(args.output / row["image"]).resolve() for row in records if row["split"] == split]
        if split == "train":paths.extend(replay_paths)
        (lists / f"{split}.txt").write_text("".join(str(path) + "\n" for path in paths))
    config = (f"path: {json.dumps(str(args.output.resolve()))}\ntrain: lists/train.txt\nval: lists/val.txt\n"
              "kpt_shape: [21, 3]\nflip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]\nnames: {0: hand}\n")
    (args.output / "hand_pose.yaml").write_text(config)
    (args.output / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    (args.output / "replay_samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in replay_records))
    report = {"status": "complete", "experiment": "bounded independent-supervision pilot",
              "official_sources": source_records, "freihand_counts": counts, "public_train_replay": 2048,
              "train_total": counts["train"] + 2048, "sampling": "fixed hash of official base sample IDs; one fixed background version per training base ID",
              "validation_scope": "1024 official evaluation samples used as pose validation, not an untouched final test",
              "person_disjoint_claimed": False, "all_background_versions_grouped": True,
              "official_train_independent_of_mediapipe": True, "public_replay_mediapipe_pseudo_labels": True,
              "visibility": "in-frame mask, not manual occlusion truth", "skipped": dict(skipped),
              "samples_sha256": sha256(args.output / "samples.jsonl"), "prepare_code_sha256": sha256(Path(__file__)),
              "replay_manifest_sha256": sha256(args.output / "replay_samples.jsonl"),
              "ipn_outer_validation_used_for_pose_training_or_selection": False, "ipn_test_opened": False}
    atomic_json(args.output / "dataset_audit.json", report)
    print(json.dumps({"stage": "freihand_prepared", "counts": counts, "train_replay": 2048}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/freihand_archives"))
    parser.add_argument("--output", type=Path, default=Path("data/freihand_pose"))
    parser.add_argument("--replay-list", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=8192);parser.add_argument("--val-samples", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.train_samples <= 32560 or not 1 <= args.val_samples <= 3960:parser.error("Invalid fixed subset size")
    prepare(args)
