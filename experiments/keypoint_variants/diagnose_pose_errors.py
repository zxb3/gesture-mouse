"""Per-joint and error-source analysis for the frozen hand-presence checkpoint."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))


import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from hand_keypoint_model import FINGERTIPS, decode_heatmaps, draw_skeleton, letterbox, model_input
from ipn_data import sha256
from prepare_freihand_trial import convert, find_member
from preview_hand_keypoints import load_model


JOINTS = ["wrist", "thumb_1", "thumb_2", "thumb_3", "thumb_tip",
          "index_1", "index_2", "index_3", "index_tip",
          "middle_1", "middle_2", "middle_3", "middle_tip",
          "ring_1", "ring_2", "ring_3", "ring_tip",
          "pinky_1", "pinky_2", "pinky_3", "pinky_tip"]
FINGERS = {"wrist": [0], "thumb": list(range(1, 5)), "index": list(range(5, 9)),
           "middle": list(range(9, 13)), "ring": list(range(13, 17)),
           "pinky": list(range(17, 21)), "fingertips": list(FINGERTIPS)}


def open_joined_archive(parts):
    files = sorted(parts.glob("*.bin"), key=lambda path: int(path.stem))
    if not files:
        raise FileNotFoundError(f"No archive chunks in {parts}")
    temp = tempfile.TemporaryFile(mode="w+b")
    digest = hashlib.sha256()
    size = 0
    for path in files:
        with path.open("rb") as src:
            while block := src.read(8 * 1024 * 1024):
                temp.write(block)
                digest.update(block)
                size += len(block)
    temp.seek(0)
    return temp, digest.hexdigest(), size


def targets_from_archive(parts):
    archive_file, archive_sha, archive_size = open_joined_archive(parts)
    archive = zipfile.ZipFile(archive_file)
    xyz = json.loads(archive.read(find_member(archive, "evaluation_xyz.json")))
    cameras = json.loads(archive.read(find_member(archive, "evaluation_K.json")))
    if len(xyz) != 3960 or len(cameras) != 3960:
        raise ValueError("Unexpected official FreiHAND evaluation annotation count")
    return archive, archive_file, xyz, cameras, archive_sha, archive_size


def summarize(values, mask, threshold):
    vals = values[mask]
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return {"count": 0}
    return {"count": int(len(vals)), "mean_error_box": float(vals.mean()),
            "median_error_box": float(np.median(vals)),
            "pck_0_1": float((vals <= .1).mean()), "pck_0_2": float((vals <= .2).mean()),
            "pck_threshold": threshold}


def gated_pck(values, mask, threshold):
    total = int(np.asarray(mask).sum())
    vals = np.asarray(values)[mask]
    if not total:
        return {"visible_count": 0, "accepted_count": 0, "pck_0_2_with_rejections_as_miss": None}
    accepted = np.isfinite(vals)
    return {"visible_count": total, "accepted_count": int(accepted.sum()),
            "pck_0_2_with_rejections_as_miss": float((accepted & (vals <= threshold)).sum() / total)}


def main(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    benchmark = args.benchmark
    image_dir = benchmark / "freihand_rgb"
    archive, archive_file, xyz, cameras, archive_sha, archive_size = targets_from_archive(args.archive_parts)
    rows = []
    for index, (joints, camera) in enumerate(zip(xyz, cameras, strict=True)):
        path = image_dir / f"{index:08d}.jpg"
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        h, w = frame.shape[:2]
        annotation = convert(joints, camera, w, h)
        if annotation is None:
            raise ValueError(f"Unexpected invalid FreiHAND target at {index}")
        label = np.fromstring(annotation, sep=" ")
        target = label[5:].reshape(21, 3)
        rows.append({"path": path, "id": index, "xy": target[:, :2] * (w, h),
                     "visible": target[:, 2] > 0, "box": float(max(label[3:5] * (w, h)))})

    model_path = args.weights
    checkpoint_hash = sha256(model_path)
    model = load_model(model_path)
    prediction, accepted, score = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            images, scales, offsets = zip(*(letterbox(cv2.imread(str(row["path"])), model.image_size)
                                             for row in batch))
            logits, presence = model(model_input(torch.from_numpy(np.stack(images))), return_presence=True)
            coords = decode_heatmaps(logits).numpy()
            coords = (coords - np.asarray(offsets)[:, None]) / np.asarray(scales)[:, None]
            probs = presence.sigmoid().numpy()
            prediction.extend(coords)
            score.extend(probs)
            accepted.extend(probs >= model.presence_threshold)

    prediction = np.asarray(prediction)
    accepted = np.asarray(accepted)
    score = np.asarray(score)
    target = np.stack([row["xy"] for row in rows])
    visible = np.stack([row["visible"] for row in rows])
    box = np.asarray([row["box"] for row in rows])
    raw_error = np.linalg.norm(prediction - target, axis=2) / box[:, None]
    gated_error = raw_error.copy()
    gated_error[~accepted] = np.nan
    visible_f = visible.astype(bool)

    per_joint = {}
    for index, name in enumerate(JOINTS):
        per_joint[name] = {
            "raw": summarize(raw_error[:, index], visible_f[:, index], .2),
            "presence_gated": summarize(gated_error[:, index], visible_f[:, index], .2),
            "presence_gate_including_rejections": gated_pck(gated_error[:, index], visible_f[:, index], .2),
        }
    per_group = {}
    for name, indices in FINGERS.items():
        mask = visible_f[:, indices]
        per_group[name] = {
            "raw": summarize(raw_error[:, indices], mask, .2),
            "presence_gated": summarize(gated_error[:, indices], mask, .2),
            "presence_gate_including_rejections": gated_pck(gated_error[:, indices], mask, .2),
        }

    # Remove each frame's mean signed displacement to test whether a global offset explains errors.
    residual = (prediction - target) / box[:, None, None]
    residual[~visible_f] = np.nan
    frame_shift = np.nanmean(residual, axis=1)
    centered = residual - frame_shift[:, None, :]
    centered_error = np.linalg.norm(centered, axis=2)
    centered_summary = summarize(centered_error, visible_f, .2)
    raw_summary = summarize(raw_error, visible_f, .2)
    joint_dist = np.nanmean(raw_error, axis=1)
    accepted_scores = joint_dist[accepted]

    # Render eight highest-error accepted predictions beside official annotations.
    candidates = np.flatnonzero(accepted)
    worst = candidates[np.argsort(joint_dist[candidates])[-8:][::-1]]
    tiles = []
    for index in worst:
        row = rows[int(index)]
        frame = cv2.imread(str(row["path"]))
        views = [("FreiHAND annotation", row["xy"]), ("Self-trained CNN", prediction[index])]
        rendered = []
        for title, xy in views:
            image = draw_skeleton(frame, xy)
            cv2.rectangle(image, (0, 0), (image.shape[1], 23), (25, 25, 25), -1)
            cv2.putText(image, title, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            rendered.append(image)
        pair = np.hstack(rendered)
        pair = cv2.copyMakeBorder(pair, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(pair, f"worst accepted | sample {row['id']} | mean normalized error {joint_dist[index]:.3f}",
                    (7, pair.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(pair)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    image = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overlay_path = args.output.with_suffix(".jpg")
    if not cv2.imwrite(str(overlay_path), image):
        raise OSError(f"Could not write {overlay_path}")

    result = {
        "checkpoint_sha256": checkpoint_hash,
        "archive_sha256": archive_sha,
        "archive_size_bytes": archive_size,
        "frames": len(rows), "presence_accepted": int(accepted.sum()),
        "presence_rejected": int((~accepted).sum()),
        "presence_threshold": model.presence_threshold,
        "presence_score_quantiles": {str(q): float(np.quantile(score, q)) for q in [0, .05, .25, .5, .75, .95, 1]},
        "accepted_frame_error_mean_box_median": float(np.median(accepted_scores)),
        "all_joint_raw": raw_summary,
        "all_joint_after_presence_gate": summarize(gated_error, visible_f, .2),
        "all_joint_gate_pck_with_rejections_as_miss": gated_pck(gated_error, visible_f, .2),
        "translation_corrected_all_joint": centered_summary,
        "translation_shift_magnitude_median_box": float(np.nanmedian(np.linalg.norm(frame_shift, axis=1))),
        "per_joint": per_joint, "per_group": per_group,
        "worst_accepted_samples": [{"id": int(index), "mean_error_box": float(joint_dist[index]),
                                    "presence_score": float(score[index])} for index in worst],
        "overlay": str(overlay_path),
        "note": "Translation-corrected score subtracts each frame's mean signed joint error; diagnostic only, not a deployable metric.",
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    archive.close()
    archive_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-parts", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
