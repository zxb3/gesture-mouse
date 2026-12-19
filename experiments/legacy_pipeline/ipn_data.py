"""Validate original IPN RGB annotations and build isolated-action manifests.

Only original 320x240 distributed RGB frames match this timeline. The newer
IPN HandS 640x480/fps=30 timeline must not be substituted.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re


LABELS = ("D0X", "B0A", "B0B", "G01", "G02", "G03", "G04", "G05",
          "G06", "G07", "G08", "G09", "G10", "G11")
MEANINGS = ("non_gesture", "point_one", "point_two", "left_click", "right_click",
            "throw_up", "throw_down", "throw_left", "throw_right", "open_twice",
            "left_double_click", "right_double_click", "zoom_in", "zoom_out")
VIDEO = re.compile(r"^(?P<group>[A-Za-z0-9]+_[0-9]+)_[LR]_#[0-9]+$")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def participant_group(video):
    match = VIDEO.fullmatch(video)
    if not match:
        raise ValueError(f"Unsupported video ID: {video}")
    return match["group"]


def read_metadata(path):
    videos = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            video = row["Video Name"]
            participant_group(video)
            if video in videos or row["Set"] not in {"train", "test"} or int(row["Frames"]) < 1:
                raise ValueError(f"Invalid or duplicate metadata: {video}")
            videos[video] = {"frames": int(row["Frames"]), "official_split": row["Set"],
                             "group": participant_group(video)}
    if not videos:
        raise ValueError("Empty IPN metadata")
    return videos


def read_segments(path, videos):
    segments = []
    intervals = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            video, label = row["video"], row["label"]
            start, end, count = (int(row[name]) for name in ("t_start", "t_end", "frames"))
            if video not in videos or label not in LABELS or int(row["id"]) != LABELS.index(label) + 1:
                raise ValueError(f"Invalid video or class: {row}")
            if not 1 <= start <= end <= videos[video]["frames"] or count != end - start + 1:
                raise ValueError(f"Invalid frame interval: {row}")
            record = dict(video=video, group=videos[video]["group"], label=label,
                          label_id=LABELS.index(label), start=start, end=end)
            segments.append(record)
            intervals[video].append((start, end))
    if set(intervals) != set(videos):
        raise ValueError("Annotation and metadata video IDs differ")
    gaps = []
    for video, items in intervals.items():
        previous = 0
        for start, end in sorted(items):
            if start <= previous:
                raise ValueError(f"Overlapping segments in {video}")
            if start > previous + 1:
                gaps.append(dict(video=video, start=previous + 1, end=start - 1))
            previous = end
        if previous < videos[video]["frames"]:
            gaps.append(dict(video=video, start=previous + 1, end=videos[video]["frames"]))
    return sorted(segments, key=lambda x: (x["video"], x["start"])), gaps


def assign_splits(videos, seed=42, validation_fraction=.2):
    if not 0 < validation_fraction < .5:
        raise ValueError("Validation fraction must be between zero and 0.5")
    groups = defaultdict(set)
    for info in videos.values():
        groups[info["official_split"]].add(info["group"])
    if groups["train"] & groups["test"]:
        raise ValueError("Official train/test participant groups overlap")
    if len(groups["train"]) < 2 or not groups["test"]:
        raise ValueError("Need at least two training groups and one test group")
    ordered = sorted(groups["train"], key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    number = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
    validation = set(ordered[:number])
    return {video: ("test" if info["official_split"] == "test" else
                    "val" if info["group"] in validation else "train") for video, info in videos.items()}


def frame_indices(start, end, length):
    if not 1 <= start <= end or length < 2:
        raise ValueError("Invalid clip interval or length")
    return [start + round(i * (end - start) / (length - 1)) for i in range(length)]


def build(annotations, metadata, output, length=16, seed=42, frames=None, inventory=None):
    if Path(output).exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    videos = read_metadata(metadata)
    segments, gaps = read_segments(annotations, videos)
    source_gaps = list(gaps)
    source_annotated_frames = sum(r["end"] - r["start"] + 1 for r in segments)
    corrections = []
    actual_jpeg_frames = None
    if inventory is not None:
        actual = {}
        for path in sorted(Path(inventory).glob("*.inventory.json")):
            entries = json.loads(path.read_text())["videos"]
            if actual.keys() & entries.keys():
                raise ValueError("Video occurs in more than one RGB archive")
            actual.update(entries)
        if set(actual) != set(videos):
            raise ValueError("Complete JPEG inventories for all 200 videos are required")
        for video, info in actual.items():
            if not info["contiguous"] or info["last_index"] not in {videos[video]["frames"], videos[video]["frames"] - 1}:
                raise ValueError(f"Unexpected JPEG timeline difference in {video}")
        actual_jpeg_frames = sum(info["jpeg_frames"] for info in actual.values())
        corrected = []
        for record in segments:
            end = min(record["end"], actual[record["video"]]["last_index"])
            if end != record["end"]:
                corrections.append(dict(video=record["video"], label=record["label"],
                                        original_start=record["start"], original_end=record["end"],
                                        corrected_end=end, reason="declared tail exceeds actual contiguous JPEG sequence"))
            if record["start"] <= end:
                corrected.append(dict(record, end=end))
        segments = corrected
        gaps = [dict(g, end=min(g["end"], actual[g["video"]]["last_index"])) for g in source_gaps
                if g["start"] <= actual[g["video"]]["last_index"]]
    splits = assign_splits(videos, seed)
    rows, requested = [], defaultdict(set)
    counts = {split: Counter() for split in ("train", "val", "test")}
    for index, record in enumerate(segments):
        indices = frame_indices(record["start"], record["end"], length)
        row = dict(record, segment_id=index, split=splits[record["video"]], frame_indices=indices)
        rows.append(row)
        requested[record["video"]].update(indices)
        counts[row["split"]][row["label"]] += 1
    missing = []
    if frames is not None:
        frames = Path(frames)
        for video, indices in requested.items():
            for index in sorted(indices):
                name = f"{video}/{video}_{index:06d}.jpg"
                if not (frames / name).is_file():
                    missing.append(name)
        if missing:
            raise FileNotFoundError(f"{len(missing)} sampled original RGB frames missing; first: {missing[0]}")
    report = {
        "dataset": "Original IPN Hand", "license": "CC-BY-4.0",
        "timeline": "original_distributed_320x240_frames_1_based_inclusive",
        "task": "isolated RGB action classification, NOT per-frame button-down labels",
        "seed": seed, "clip_length": length, "labels": list(LABELS), "meanings": list(MEANINGS),
        "inputs": {str(p): sha256(p) for p in (annotations, metadata)},
        "videos": len(videos), "segments": len(rows),
        "metadata_frames": sum(v["frames"] for v in videos.values()),
        "actual_jpeg_frames": actual_jpeg_frames,
        "source_annotated_frames": source_annotated_frames,
        "source_unannotated_frames": sum(g["end"] - g["start"] + 1 for g in source_gaps),
        "jpeg_inventory_verified": inventory is not None, "tail_corrections": corrections,
        "annotated_frames": sum(r["end"] - r["start"] + 1 for r in rows),
        "unannotated_intervals": gaps, "unannotated_frames": sum(g["end"] - g["start"] + 1 for g in gaps),
        "split_counts": {split: {"videos": sum(s == split for s in splits.values()),
                                  "groups": len({videos[v]["group"] for v, s in splits.items() if s == split}),
                                  "segments": sum(counts[split].values()), "classes": dict(counts[split])}
                         for split in counts},
        "grouping": "scene prefix + local participant token from video ID; 50 groups of four videos in this release",
        "group_disjoint": True, "rgb_frames_verified": frames is not None,
        "sampled_unique_frames": sum(len(v) for v in requested.values()),
        "limitations": ["Do not mix IPN HandS resampled frames with these indices.",
                        "A click segment contains extended, bent and transition frames.",
                        "Isolated action accuracy does not establish live click/drag performance."]}
    output = Path(output)
    output.mkdir(parents=True)
    (output / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/ipn_audit/original_Annot_List.txt"))
    parser.add_argument("--metadata", type=Path, default=Path("data/ipn_audit/original_metadata.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/ipn_rgb"))
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=Path, help="Also verify every sampled frame before marking data ready")
    parser.add_argument("--inventory", type=Path, help="Folder of complete JPEG inventories from all five RGB archives")
    args = parser.parse_args()
    result = build(args.annotations, args.metadata, args.output, args.length, args.seed, args.frames, args.inventory)
    print(json.dumps({k: result[k] for k in ("segments", "videos", "split_counts", "rgb_frames_verified")}))
