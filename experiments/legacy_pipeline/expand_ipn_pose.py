"""Expand original IPN TRAIN pseudo labels, preserving the existing 24/6 pose split.

No model training and no new action-label inference. Original IPN segment labels are
retained as metadata, never reinterpreted as per-frame mouse button states.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from extract_landmarks import TASK_SHA, extract_one, initialize
from fetch_ipn import extract_sampled
from ipn_data import LABELS, MEANINGS, sha256
from landmark_features import fingerprint, load_cache, read_manifest

CLICK_CLASSES = {"G01", "G02", "G08", "G09"}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rank(value):return hashlib.sha256(("pose-expand-42:" + value).encode()).hexdigest()


def sample_rows(rows):
    selected = []
    for row in rows:
        if row["split"] != "train":continue
        count = 48 if row["label"] in CLICK_CLASSES else 24
        indices = set(row["frame_indices"]) | set(np.rint(np.linspace(row["start"], row["end"], count)).astype(int).tolist())
        selected.append(dict(row, frame_indices=sorted(indices)))
    return selected


def plan(args):
    if (args.output / "plan.json").exists():
        saved = json.loads((args.output / "plan.json").read_text())
        if saved["manifest_sha256"] != sha256(args.manifest) or saved["source_code_sha256"] != sha256(Path(__file__)):
            raise ValueError("Expansion input/source changed; choose a new output directory")
        return saved
    if args.output.exists():raise FileExistsError("Choose a new expansion directory")
    rows = read_manifest(args.manifest)
    audit = json.loads(args.baseline_audit.read_text())
    train_groups = set(audit["pose_train_groups"])
    inner_groups = set(audit["pose_val_groups"])
    outer_groups = {row["group"] for row in rows if row["split"] in ("val", "test")}
    selected = sample_rows(rows)
    if train_groups & inner_groups or (train_groups | inner_groups) & outer_groups:
        raise ValueError("Subject split leakage")
    if {row["group"] for row in selected} != train_groups | inner_groups:
        raise ValueError("Original TRAIN participants differ from frozen 24/6 pose split")
    metadata, cache, lookup = load_cache(args.cache, sha256(args.manifest))
    records = {}
    for row in selected:
        for index in row["frame_indices"]:
            key = row["video"], index
            if key in records:raise ValueError("Overlapping original action segments")
            records[key] = {"video": row["video"], "frame": index, "group": row["group"],
                            "pose_split": "val" if row["group"] in inner_groups else "train",
                            "outer_action_split": "train", "action_label": row["label"],
                            "action_meaning": MEANINGS[row["label_id"]], "segment_id": row["segment_id"],
                            "prediction_origin": "reused" if key in lookup else "new"}
    cache.close()
    args.output.mkdir(parents=True)
    (args.output / "expanded_clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in selected))
    (args.output / "requested_frames.jsonl").write_text("".join(json.dumps(records[key]) + "\n" for key in sorted(records)))
    result = {"purpose": "expanded MediaPipe pseudo-labels; no training; no new action labels",
              "manifest_sha256": sha256(args.manifest), "expanded_manifest_sha256": sha256(args.output / "expanded_clips.jsonl"),
              "requested_frames_sha256": sha256(args.output / "requested_frames.jsonl"),
              "source_code_sha256": sha256(Path(__file__)), "extract_code_sha256": sha256(Path(__file__).with_name("extract_landmarks.py")),
              "baseline_audit_sha256": sha256(args.baseline_audit), "teacher_cache_sha256": metadata["data_sha256"],
              "teacher_pipeline_sha256": metadata["pipeline_sha256"], "teacher_weights_sha256": TASK_SHA,
              "pose_train_groups": sorted(train_groups), "pose_val_groups": sorted(inner_groups),
              "outer_heldout_groups_excluded": sorted(outer_groups), "training_clips": len(selected),
              "requested_frames": len(records), "prediction_origins": dict(Counter(row["prediction_origin"] for row in records.values())),
              "sampling": "union of original 16 samples plus 24 uniform samples; 48 for G01/G02/G08/G09",
              "test_images_opened": False, "outer_action_val_images_opened": False}
    write_json(args.output / "plan.json", result)
    print(json.dumps({"stage": "planned", **{k: result[k] for k in ("requested_frames", "prediction_origins", "training_clips")}}), flush=True)
    return result


def extract_archive(item):
    archive, manifest, destination = map(Path, item)
    source = json.loads(archive.with_suffix(archive.suffix + ".source.json").read_text())
    if sha256(archive) != source["sha256"]:raise ValueError("Original RGB archive checksum mismatch")
    found = extract_sampled(archive, manifest, destination)
    return {"archive": archive.name, "sha256": source["sha256"], "matched": found}


def extract(args):
    marker = args.output / "extraction.json"
    if marker.exists():return
    files = sorted(args.archives.glob("frames[0-9][0-9].tgz"))
    if len(files) != 5:raise ValueError("Need all five verified original RGB archives")
    tasks = [(str(path), str(args.output / "expanded_clips.jsonl"), str(args.frames)) for path in files]
    results = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(extract_archive, item) for item in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            print(json.dumps({"stage": "extracting", "archives_complete": len(results), "archives_total": len(files)}), flush=True)
    for row in read_jsonl(args.output / "requested_frames.jsonl"):
        if not frame_path(args, row).is_file():raise FileNotFoundError(frame_path(args, row))
    write_json(marker, {"status": "complete", "archives": results})


def frame_path(args, row):return args.frames / row["video"] / f"{row['video']}_{row['frame']:06d}.jpg"


def read_jsonl(path):return [json.loads(line) for line in path.read_text().splitlines()]


def label(args, planned):
    final = args.output / "teacher_cache/landmarks.npz"
    if final.exists() and (args.output / "teacher_cache/metadata.json").exists():return
    if sha256(args.weights) != TASK_SHA or importlib.metadata.version("mediapipe") != "0.10.35":
        raise ValueError("Unexpected teacher model or MediaPipe version")
    rows = read_jsonl(args.output / "requested_frames.jsonl")
    new = [row for row in rows if row["prediction_origin"] == "new"]
    work = args.output / ".work";work.mkdir(exist_ok=True)
    done = 0
    for path in work.glob("part_*.npz"):
        with np.load(path, allow_pickle=False) as part:done += len(part["indices"])
    if done > len(new):raise ValueError("Unexpected partial prediction cache")
    start = time.monotonic()
    items = [(row["video"], row["frame"], str(frame_path(args, row))) for row in new[done:]]
    if items:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(str(args.weights.resolve()), .5)) as pool:
            batch = []
            for result in pool.map(extract_one, items, chunksize=32):
                batch.append(result)
                if len(batch) == 1024 or done + len(batch) == len(new):
                    indices = np.arange(done, done + len(batch))
                    for offset, result in enumerate(batch):
                        wanted = new[done + offset]
                        if result[:2] != (wanted["video"], wanted["frame"]):raise ValueError("Teacher ordering mismatch")
                    path = work / f"part_{done:07d}.npz"
                    temporary = path.with_suffix(".npz.tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, indices=indices, features=np.stack([item[2] for item in batch]),
                                            points=np.stack([item[3] for item in batch]), sizes=np.asarray([item[4] for item in batch]))
                    temporary.replace(path);done += len(batch);batch = []
                    status = {"stage": "labeling", "new_frames_done": done, "new_frames_total": len(new),
                              "elapsed_seconds_this_run": time.monotonic() - start}
                    write_json(args.output / "status.json", status);print(json.dumps(status), flush=True)
    old_meta, old, lookup = load_cache(args.cache, sha256(args.manifest))
    old_features, old_points, old_sizes = old["features"], old["points"], old["sizes"]
    features = np.zeros((len(rows), 2, 72), np.float32)
    points = np.zeros((len(rows), 2, 21, 3), np.float32)
    sizes = np.zeros((len(rows), 2), np.int32)
    target = {(row["video"], row["frame"]): i for i, row in enumerate(rows)}
    for row in rows:
        if row["prediction_origin"] == "reused":
            key = row["video"], row["frame"];i, j = target[key], lookup[key]
            features[i], points[i], sizes[i] = old_features[j], old_points[j], old_sizes[j]
    old.close()
    covered = set()
    for part in sorted(work.glob("part_*.npz")):
        with np.load(part, allow_pickle=False) as data:
            part_features, part_points, part_sizes = data["features"], data["points"], data["sizes"]
            for j, index in enumerate(data["indices"]):
                if int(index) in covered:raise ValueError("Duplicate partial prediction")
                covered.add(int(index));row = new[int(index)];i = target[row["video"], row["frame"]]
                features[i], points[i], sizes[i] = part_features[j], part_points[j], part_sizes[j]
    if covered != set(range(len(new))):raise ValueError("Incomplete new predictions")
    final.parent.mkdir(exist_ok=True)
    np.savez_compressed(final, features=features, points=points, sizes=sizes,
                        videos=np.asarray([r["video"] for r in rows]), frames=np.asarray([r["frame"] for r in rows]))
    metadata = {"status": "complete", "frames": len(rows), "data_sha256": sha256(final),
                "requested_frames_sha256": planned["requested_frames_sha256"], "reused_cache_sha256": old_meta["data_sha256"],
                "reused_pipeline_sha256": old_meta["pipeline_sha256"], "new_prediction_pipeline": {
                    "model_sha256": TASK_SHA, "mediapipe": importlib.metadata.version("mediapipe"),
                    "opencv": cv2.__version__, "numpy": np.__version__, "running_mode": "IMAGE; independent frames",
                    "confidence": .5, "num_hands": 2, "code_sha256": planned["extract_code_sha256"]},
                "hand_counts": dict(Counter(str(int(value)) for value in features[:, :, -1].sum(1))),
                "new_frames": len(new), "reused_frames": len(rows) - len(new), "pseudo_labels_not_manual_truth": True}
    write_json(final.parent / "metadata.json", metadata)
    print(json.dumps({"stage": "teacher_cache_complete", "frames": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "extract", "label", "run"), default="run", nargs="?")
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb_ready/clips.jsonl"))
    parser.add_argument("--baseline-audit", type=Path, default=Path("artifacts/ipn/pose_domain_trial/domain_audit.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/ipn_landmarks_20261130"))
    parser.add_argument("--archives", type=Path, default=Path("data/ipn_archives"))
    parser.add_argument("--frames", type=Path, default=Path("data/ipn_frames"))
    parser.add_argument("--weights", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=Path("data/ipn_pose_expanded_20261201"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:parser.error("Workers must be positive")
    planned = plan(args)
    if args.stage in ("extract", "run"):extract(args)
    if args.stage in ("label", "run"):label(args, planned)


if __name__ == "__main__":main()
