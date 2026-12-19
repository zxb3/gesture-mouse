"""Score a frozen keypoint checkpoint on held-out IPN frames."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "experiments/keypoint_variants"))
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "experiments/legacy_pipeline"))


import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from export_expanded_pose import hand_annotation
from hand_keypoint_model import FINGERTIPS, decode_heatmaps, draw_skeleton, letterbox, model_input
from ipn_data import LABELS, sha256
from landmark_features import read_manifest
from preview_hand_keypoints import load_model, predict_with_presence
from train_hand_presence import presence_scores, read_negative_split


def test_references(args):
    clips = [row for row in read_manifest(args.manifest) if row["split"] == "test"]
    test_groups = {clip["group"] for clip in clips}
    pose_groups = {json.loads(line)["group"] for line in args.training_manifest.read_bytes().splitlines()}
    if test_groups & pose_groups:
        raise ValueError("Test subjects overlap the pose training or validation subjects")

    labels = defaultdict(set)
    groups = {}
    for clip in clips:
        for frame in clip["frame_indices"]:
            key = (clip["video"], frame)
            labels[key].add(clip["label"])
            groups[key] = clip["group"]

    rows = []
    coverage = Counter()
    with np.load(args.reference, allow_pickle=False) as data:
        if str(data["manifest_sha256"]) != sha256(args.manifest):
            raise ValueError("Reference cache belongs to a different clip manifest")
        keys = list(zip(data["videos"].tolist(), data["frames"].tolist()))
        if keys != sorted(labels):
            raise ValueError("Reference cache does not cover the complete official test split")
        metadata = {key: str(data[key]) for key in ("mediapipe_version", "teacher_sha256", "manifest_sha256")}
        for key, xy, observed, size in zip(keys, data["points"], data["observed"], data["sizes"], strict=True):
            if not observed.any():
                coverage["no_teacher_hand"] += 1
                continue
            hands = [hand_annotation(points, mask, *size)[0] for points, mask in zip(xy, observed)]
            valid = [hand for hand in hands if hand is not None]
            if len(valid) != 1:
                coverage["two_eligible_hands" if len(valid) == 2 else "failed_geometry_filter"] += 1
                continue
            coverage["scored_single_hand"] += 1
            hand = valid[0]
            video, frame = key
            rows.append({
                "path": args.frames / video / f"{video}_{frame:06d}.jpg",
                "id": f"{video}_{frame:06d}", "group": groups[key], "labels": labels[key],
                "xy": np.asarray(hand["xy"]) * size, "visible": np.asarray(hand["visibility"]) > 0,
                "box_side": (np.asarray(hand["bbox"][2:]) * size).max(), "size": tuple(size),
            })
    return rows, metadata, len(clips), len(test_groups), len(keys), dict(coverage)


def read_frame(row):
    bgr = cv2.imread(str(row["path"]))
    if bgr is None or (bgr.shape[1], bgr.shape[0]) != row["size"]:
        raise ValueError(f"Missing or mismatched test frame {row['path']}")
    return bgr


@torch.inference_mode()
def predict_rows(model, rows, batch_size):
    predicted = []
    probabilities = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images, scales, offsets = zip(*executor.map(lambda row: letterbox(read_frame(row), model.image_size), batch))
            rgb = torch.from_numpy(np.stack(images))
            inputs = model_input(rgb)
            if model.presence_threshold is None:
                logits = model(inputs)
            else:
                logits, presence = model(inputs, return_presence=True)
                probabilities.append(presence.sigmoid().numpy())
            points = decode_heatmaps(logits).numpy()
            predicted.append((points - np.asarray(offsets)[:, None]) / np.asarray(scales)[:, None])
    return np.concatenate(predicted), np.concatenate(probabilities) if probabilities else None


def score(distances):
    joints = distances[np.isfinite(distances)]
    tips = distances[:, FINGERTIPS]
    tips = tips[np.isfinite(tips)]
    result = {"frames": len(distances), "visible_joints": len(joints), "visible_fingertips": len(tips)}
    if len(joints) and len(tips):
        result.update(
            pck_at_0_1=float((joints <= .1).mean()), pck_at_0_2=float((joints <= .2).mean()),
            fingertip_pck_at_0_2=float((tips <= .2).mean()),
            median_error_box_normalized=float(np.median(joints)),
            mean_error_box_normalized=float(joints.mean()),
        )
    return result


def save_comparison(path, rows, predicted, distances, accepted):
    errors = np.nanmean(distances, axis=1)
    representative = sorted(range(len(rows)), key=lambda index: hashlib.sha256(rows[index]["id"].encode()).digest())
    worst = np.argsort(-errors)
    selected = []
    for tag, ranking in (("Fixed sample", representative), ("Large error", worst)):
        groups = set()
        for index in ranking:
            row = rows[index]
            if row["group"] in groups or any(index == prior for _, prior in selected):
                continue
            selected.append((tag, index))
            groups.add(row["group"])
            if len(groups) == 4:
                break
    tiles = []
    for tag, index in selected:
        row = rows[index]
        bgr = read_frame(row)
        reference = draw_skeleton(bgr, row["xy"])
        prediction = draw_skeleton(bgr, predicted[index]) if accepted[index] else bgr
        heading = "CNN prediction" if accepted[index] else "CNN: no hand"
        for image, heading in ((reference, "MediaPipe reference"), (prediction, heading)):
            cv2.rectangle(image, (0, 0), (image.shape[1], 23), (24, 24, 24), -1)
            cv2.putText(image, heading, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
        tile = np.hstack((reference, prediction))
        caption = f"{tag} | {'/'.join(sorted(row['labels']))} | {row['id']} | mean error {errors[index]:.1%} of box side"
        tile = cv2.copyMakeBorder(tile, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(tile, caption, (7, tile.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    image = np.vstack([np.hstack(tiles[index:index + 2]) for index in range(0, len(tiles), 2)])
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Unable to write {path}")


def evaluate_gate(args, model, rows, distances, accepted):
    gated_pck = np.where(accepted[:, None], distances <= .2, False)
    visible = np.isfinite(distances)
    result = {
        "threshold": model.presence_threshold,
        "positive_frames_accepted": int(accepted.sum()),
        "positive_frames": len(rows),
        "gated_pck_at_0_2": float(gated_pck.sum() / visible.sum()),
        "gated_fingertip_pck_at_0_2": float(gated_pck[:, FINGERTIPS].sum() / visible[:, FINGERTIPS].sum()),
    }
    per_click = {}
    for label in ("G01", "G02"):
        subset = np.array([row["labels"] == {label} for row in rows])
        if subset.any():
            tips = gated_pck[subset][:, FINGERTIPS]
            visible_tips = visible[subset][:, FINGERTIPS]
            per_click[label] = {"frames": int(subset.sum()), "accepted": int(accepted[subset].sum()),
                                "gated_fingertip_pck_at_0_2": float(tips.sum() / visible_tips.sum())}
    result["per_click_action"] = per_click
    if args.negatives is None:
        return result
    splits = read_manifest(args.manifest)
    groups = {row["group"] for row in splits if row["split"] == "test"}
    negatives, rows = read_negative_split(args.negatives, "test", model.image_size, groups)
    scores = presence_scores(model, negatives, args.batch, "cpu").numpy()
    false_positive = scores >= model.presence_threshold
    result.update(no_hand_frames=len(rows), no_hand_false_positives=int(false_positive.sum()),
                  no_hand_manifest_sha256=sha256(args.negatives))
    if args.baseline is not None:
        baseline = load_model(args.baseline)
        raw_frames = [cv2.imread(row["image"]) for row in rows]
        baseline_points = [predict_with_presence(baseline, frame)[0] for frame in raw_frames]
        result["baseline_no_hand_frames_with_landmarks"] = sum(xy is not None for xy in baseline_points)
        selected = []
        for outcome in (True, False):
            groups = set()
            for index in np.argsort(-scores):
                group = rows[index]["group"]
                if bool(false_positive[index]) != outcome or group in groups:
                    continue
                selected.append(index)
                groups.add(group)
                if len(groups) == 3:
                    break
        tiles = []
        for index in selected:
            image = raw_frames[index]
            old_xy = baseline_points[index]
            new_xy, _ = predict_with_presence(model, image)
            left = draw_skeleton(image, old_xy) if old_xy is not None else image.copy()
            right = draw_skeleton(image, new_xy) if new_xy is not None else image.copy()
            state = "false alarm" if new_xy is not None else "suppressed"
            for tile, title in ((left, "Baseline"), (right, f"New: {state} ({scores[index]:.3f})")):
                cv2.rectangle(tile, (0, 0), (tile.shape[1], 23), (24, 24, 24), -1)
                cv2.putText(tile, title, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.hstack((left, right)))
        if not cv2.imwrite(str(args.output / "no_hand_comparison.jpg"), np.vstack(tiles)):
            raise OSError("Unable to write no-hand comparison")
    return result


def evaluate(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    checkpoint_hash = sha256(args.weights)
    rows, metadata, clips, subjects, frames, coverage = test_references(args)
    if not rows:
        raise ValueError("No eligible single-hand reference frames")
    model = load_model(args.weights)
    predicted, probabilities = predict_rows(model, rows, args.batch)
    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite predictions")
    reference = np.stack([row["xy"] for row in rows])
    box_sides = np.array([row["box_side"] for row in rows])
    unit_error = np.linalg.norm(predicted - reference, axis=-1) / box_sides[:, None]
    unit_error[~np.stack([row["visible"] for row in rows])] = np.nan
    if sha256(args.weights) != checkpoint_hash:
        raise ValueError("Checkpoint changed during scoring")
    metrics = {
        "split": "IPN original test", "checkpoint_sha256": checkpoint_hash,
        "teacher_reference": metadata, "clips": clips, "subjects": subjects, "unique_frames": frames,
        "reference_coverage": coverage, "ambiguous_action_frames_scored": sum(len(row["labels"]) != 1 for row in rows),
        "normalization": "longer side of the reference hand box", "overall": score(unit_error),
        "per_action": {label: score(unit_error[[row["labels"] == {label} for row in rows]]) for label in LABELS},
        "per_subject": {group: score(unit_error[[row["group"] == group for row in rows]])
                        for group in sorted({row["group"] for row in rows})},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    accepted = np.ones(len(rows), bool)
    if probabilities is not None:
        accepted = probabilities >= model.presence_threshold
        metrics["presence_gate"] = evaluate_gate(args, model, rows, unit_error, accepted)
    save_comparison(args.output / "test_comparison.jpg", rows, predicted, unit_error, accepted)
    temp = args.output / "test_metrics.tmp"
    temp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output / "test_metrics.json")
    print(json.dumps({key: metrics[key] for key in ("clips", "subjects", "unique_frames", "reference_coverage", "overall")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb_ready/clips.jsonl"))
    parser.add_argument("--training-manifest", type=Path, default=Path("data/ipn_pose_expanded_20261201/sample_manifest.jsonl"))
    parser.add_argument("--frames", type=Path, default=Path("data/ipn_frames"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--negatives", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    evaluate(parser.parse_args())
