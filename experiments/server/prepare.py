import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "client"))

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from math import isfinite
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, Path as ZipPath

import yaml

from control import CLASSES


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def subject_split(subject, seed):
    digest = hashlib.sha256(f"{seed}:{subject}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    return "val" if bucket < 90 else "test"


def yolo_box(box):
    x, y, width, height = map(float, box)
    if not all(map(isfinite, (x, y, width, height))):
        raise ValueError(f"Invalid normalized box: {box}")
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(1.0, x + width), min(1.0, y + height)
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"Invalid normalized box: {box}")
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def group_samples(images, annotations, groups, seen, seed):
    by_stem = {}
    for path in images.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in by_stem:
                raise ValueError(f"Duplicate image ID in {images}: {path.stem}")
            by_stem[path.stem] = path
    json_paths = [annotations] if annotations.is_file() else sorted(annotations.rglob("*.json"))
    if not by_stem or not json_paths:
        raise ValueError(f"Missing images or annotations in {images} / {annotations}")

    documents = []
    for path in json_paths:
        with path.open(encoding="utf-8-sig") as stream:
            documents.append((str(path), json.load(stream)))
    group_records(by_stem, documents, groups, seen, seed)


def group_archive(archive, groups, seen, seed):
    """Index a HaGRID ZIP without unpacking all of its images."""
    by_stem = {}
    documents = []
    for name in sorted(archive.namelist()):
        path = ZipPath(archive, name)
        member = Path(name)
        if name.endswith("/"):
            continue
        if member.suffix.lower() in IMAGE_SUFFIXES:
            if member.stem in by_stem:
                raise ValueError(f"Duplicate image ID in archive: {member.stem}")
            by_stem[member.stem] = path
        elif member.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8-sig") as stream:
                raw = json.load(stream)
            if isinstance(raw, dict) and any(
                isinstance(record, dict) and "bboxes" in record for record in raw.values()
            ):
                documents.append((name, raw))
    if not by_stem or not documents:
        raise ValueError("Archive must contain images and original HaGRID JSON annotations")
    group_records(by_stem, documents, groups, seen, seed)


def group_records(by_stem, documents, groups, seen, seed):
    for path, raw in documents:
        for image_id, annotation in raw.items():
            if image_id in seen or image_id not in by_stem:
                continue
            subject = str(annotation.get("user_id") or "").strip()
            if not subject:
                raise ValueError(f"Missing user_id for {image_id} in {path}")
            targets = annotation["labels"]
            boxes = annotation["bboxes"]
            if len(targets) != len(boxes):
                raise ValueError(f"Mismatched boxes and labels for {image_id} in {path}")
            gesture_ids = [CLASSES.index(label) if label in CLASSES else len(CLASSES) - 1 for label in targets]
            rows = [
                f"{class_id} " + " ".join(f"{value:.8f}" for value in yolo_box(box))
                for class_id, box in zip(gesture_ids, boxes)
            ]
            # Balance by the first command gesture, or use the idle/background pool.
            primary = next((CLASSES[i] for i in gesture_ids if i < len(CLASSES) - 1), "no_gesture")
            groups[subject_split(subject, seed), primary].append((by_stem[image_id], rows, subject))
            seen.add(image_id)


def prepare(sources, output, limits, seed, archives=()):
    with ExitStack() as stack:
        opened = [stack.enter_context(ZipFile(path)) for path in archives]
        return _prepare(sources, output, limits, seed, opened, archives)


def _prepare(sources, output, limits, seed, opened, archives):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    groups = defaultdict(list)
    seen = set()
    for images, annotations in sources:
        group_samples(images, annotations, groups, seen, seed)
    for archive in opened:
        group_archive(archive, groups, seen, seed)

    randomizer = random.Random(seed)
    selections = {}
    for split, limit in limits.items():
        for gesture in CLASSES:
            candidates = sorted(groups[split, gesture], key=lambda item: Path(item[0].name).stem)
            if not candidates:
                raise ValueError(f"No samples for {split}/{gesture}. Add more distinct subjects or sources.")
            selections[split, gesture] = randomizer.sample(candidates, min(limit, len(candidates)))

    stats = {phase: {"images": Counter(), "boxes": Counter(), "subjects": set()} for phase in limits}
    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gesture-data-", dir=output.parent) as staging:
        root = Path(staging) / output.name
        for split in limits:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for (split, gesture), samples in selections.items():
            for image, rows, subject in samples:
                with image.open("rb") as source, (root / "images" / split / image.name).open("wb") as target:
                    shutil.copyfileobj(source, target)
                (root / "labels" / split / f"{Path(image.name).stem}.txt").write_text(
                    "\n".join(rows) + "\n" if rows else "", encoding="utf-8",
                )
                stats[split]["images"][gesture] += 1
                stats[split]["boxes"].update(CLASSES[int(row.split()[0])] for row in rows)
                stats[split]["subjects"].add(subject)
                manifest.append({"image": image.name, "subject": subject, "split": split,
                                 "primary_gesture": gesture})

        phases = list(limits)
        if any(stats[a]["subjects"] & stats[b]["subjects"]
               for i, a in enumerate(phases) for b in phases[i + 1:]):
            raise ValueError("Subject leakage across splits")

        summary = {
            split: {"images": dict(item["images"]), "boxes": dict(item["boxes"]),
                    "subjects": len(item["subjects"])}
            for split, item in stats.items()
        }
        config = {split: f"images/{split}" for split in limits}
        config["names"] = dict(enumerate(CLASSES))
        (root / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (root / "dataset_summary.json").write_text(
            json.dumps({"seed": seed, "limits": limits, "splits": summary,
                        "subject_disjoint": True,
                        "class_mapping": {name: name for name in CLASSES[:4]} | {"other": "no_gesture"},
                        "sources": [[str(i.resolve()), str(a.resolve())] for i, a in sources],
                        "archives": [str(path.resolve()) for path in archives]}, indent=2) + "\n", encoding="utf-8",
        )
        (root / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8",
        )
        root.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build a subject-disjoint gesture detection dataset")
    parser.add_argument("--source", nargs=2, type=Path, action="append", default=[],
                        metavar=("IMAGES", "ANNOTATIONS"), help="Image directory and HaGRID JSON file/directory")
    parser.add_argument("--archive", type=Path, action="append", default=[],
                        help="HaGRID ZIP containing images and original annotations (no extraction required)")
    parser.add_argument("--output", type=Path, default=Path("data/gesture_yolo"))
    parser.add_argument("--train-per-class", type=int, default=600)
    parser.add_argument("--val-per-class", type=int, default=120)
    parser.add_argument("--test-per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.source and not args.archive:
        parser.error("Provide --source or --archive")
    limits = {"train": args.train_per_class, "val": args.val_per_class, "test": args.test_per_class}
    if min(limits.values()) < 1:
        parser.error("Each sample limit must be positive")
    try:
        summary = prepare(args.source, args.output, limits, args.seed, args.archive)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")
    print(json.dumps(summary, indent=2))
    print(f"Dataset config: {args.output.resolve() / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
