"""Train the XL hand keypoint model with hand-box crops and scale jitter."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))


_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from hand_keypoint_model import (
    HandKeypointPresenceXLModel, NUM_JOINTS, decode_heatmaps, letterbox, model_input,
)
from ipn_data import sha256
from train_hand_keypoints import atomic_json, atomic_save, evaluate, load_split, read_samples, save_preview
from train_hand_presence import calibrate, read_negative_split
from train_hand_presence_gaussian import gaussian_heatmap_loss
from train_hand_presence_xl import read_freihand_train


def load_original(row, root):
    path = Path(root) / row["image"]
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    height, width = bgr.shape[:2]
    hand = row["hands"][0]
    xy = np.asarray(hand["xy"], np.float32) * np.array((width, height), np.float32)
    visible = np.asarray(hand["visibility"]) > 0
    box = np.asarray(hand["bbox"], np.float32) * np.array((width, height, width, height), np.float32)
    if xy.shape != (NUM_JOINTS, 2) or not np.isfinite(xy).all() or max(box[2], box[3]) <= 0:
        raise ValueError(f"Invalid annotation: {path}")
    return {"bgr": bgr, "xy": xy, "visible": visible, "box": box}


def load_originals(rows, root, workers):
    unique = {}
    for row in rows:
        key = str(Path(root) / row["image"])
        if key not in unique:
            unique[key] = row
    with ThreadPoolExecutor(max_workers=workers) as executor:
        loaded = dict(zip(unique, executor.map(lambda row: load_original(row, root), unique.values())))
    return [loaded[str(Path(root) / row["image"])] for row in rows]


def whole_split(originals, size):
    n = len(originals)
    images = np.empty((n, size, size, 3), np.uint8)
    points = np.empty((n, NUM_JOINTS, 2), np.float32)
    visible = np.empty((n, NUM_JOINTS), bool)
    boxes = np.empty(n, np.float32)
    for index, sample in enumerate(originals):
        images[index], points[index], visible[index], boxes[index] = whole_frame(sample, size)
    return tuple(torch.from_numpy(array) for array in (images, points, visible, boxes))


def inside_input(xy, size):
    return ((xy[:, 0] >= 0) & (xy[:, 0] < size) & (xy[:, 1] >= 0) & (xy[:, 1] < size))


def whole_frame(sample, size):
    rgb, scale, offset = letterbox(sample["bgr"], size)
    xy = sample["xy"] * scale + offset
    visible = sample["visible"] & inside_input(xy, size)
    box_side = max(sample["box"][2] * float(scale[0]), sample["box"][3] * float(scale[1]))
    return rgb, xy.astype(np.float32), visible, np.float32(box_side)


def square_crop(sample, size, length, center_x, center_y):
    bgr = sample["bgr"]
    height, width = bgr.shape[:2]
    length = int(round(min(max(float(length), 16.0), float(min(height, width)))))
    x0 = int(round(min(max(center_x - length / 2, 0.0), width - length)))
    y0 = int(round(min(max(center_y - length / 2, 0.0), height - length)))
    crop = bgr[y0:y0 + length, x0:x0 + length]
    interpolation = cv2.INTER_AREA if length > size else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=interpolation), cv2.COLOR_BGR2RGB)
    scale = size / length
    xy = (sample["xy"] - (x0, y0)) * scale
    visible = sample["visible"] & inside_input(xy, size)
    box_side = max(sample["box"][2], sample["box"][3]) * scale
    return rgb, xy.astype(np.float32), visible, np.float32(box_side)


def sample_training(sample, size, rng, args):
    if rng.random() < args.full_frame_prob:
        rgb, xy, visible, box_side = whole_frame(sample, size)
    else:
        side = float(max(sample["box"][2], sample["box"][3]))
        factor = float(np.exp(rng.uniform(np.log(args.crop_scale_min), np.log(args.crop_scale_max))))
        length = side * factor
        shift = args.crop_shift * length
        center_x = float(sample["box"][0]) + rng.uniform(-shift, shift)
        center_y = float(sample["box"][1]) + rng.uniform(-shift, shift)
        rgb, xy, visible, box_side = square_crop(sample, size, length, center_x, center_y)
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
        xy = xy.copy()
        xy[:, 0] = size - 1 - xy[:, 0]
    return rgb, xy, visible, box_side


def iter_batches(originals, size, batch_size, rng, args):
    order = rng.permutation(len(originals))
    for start in range(0, len(originals), batch_size):
        images, points, visible, boxes = [], [], [], []
        for index in order[start:start + batch_size]:
            rgb, xy, vis, box_side = sample_training(originals[int(index)], size, rng, args)
            images.append(rgb)
            points.append(xy)
            visible.append(vis)
            boxes.append(box_side)
        yield (torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(points)),
               torch.from_numpy(np.stack(visible)), torch.from_numpy(np.asarray(boxes, np.float32)))


def fixed_crop_split(originals, size, factor):
    n = len(originals)
    images = np.empty((n, size, size, 3), np.uint8)
    points = np.empty((n, NUM_JOINTS, 2), np.float32)
    visible = np.empty((n, NUM_JOINTS), bool)
    boxes = np.empty(n, np.float32)
    for index, sample in enumerate(originals):
        side = float(max(sample["box"][2], sample["box"][3]))
        (images[index], points[index], visible[index], boxes[index]) = square_crop(
            sample, size, side * factor, float(sample["box"][0]), float(sample["box"][1]))
    return tuple(torch.from_numpy(array) for array in (images, points, visible, boxes))


def crop_split_from_predictions(originals, predictions, size, span_factor):
    n = len(originals)
    images = np.empty((n, size, size, 3), np.uint8)
    points = np.empty((n, NUM_JOINTS, 2), np.float32)
    visible = np.empty((n, NUM_JOINTS), bool)
    boxes = np.empty(n, np.float32)
    for index, (sample, predicted) in enumerate(zip(originals, predictions)):
        low, high = predicted.min(axis=0), predicted.max(axis=0)
        center = (low + high) / 2
        span = float(np.max(high - low))
        (images[index], points[index], visible[index], boxes[index]) = square_crop(
            sample, size, span * span_factor, float(center[0]), float(center[1]))
    return tuple(torch.from_numpy(array) for array in (images, points, visible, boxes))


@torch.inference_mode()
def whole_frame_predictions(model, originals, size, batch_size, device):
    model.eval()
    outputs = []
    for start in range(0, len(originals), batch_size):
        chunk = originals[start:start + batch_size]
        images, scales, offsets = [], [], []
        for sample in chunk:
            rgb, scale, offset = letterbox(sample["bgr"], size)
            images.append(rgb)
            scales.append(scale)
            offsets.append(offset)
        logits = model(model_input(torch.from_numpy(np.stack(images)).to(device)))
        xy = decode_heatmaps(logits).cpu().numpy()
        xy = (xy - np.asarray(offsets)[:, None]) / np.asarray(scales)[:, None]
        outputs.append(xy)
    return np.concatenate(outputs)


def evaluate_protocols(model, val_originals, whole_val, size, batch_size, device):
    result = {"whole_frame": evaluate(model, whole_val, batch_size, device)[0]}
    for factor in (1.4, 1.6, 2.0):
        arrays = fixed_crop_split(val_originals, size, factor)
        result[f"oracle_crop_x{factor:g}"] = evaluate(model, arrays, batch_size, device)[0]
    predicted = whole_frame_predictions(model, val_originals, size, batch_size, device)
    for span_factor in (1.6, 1.8, 2.2):
        arrays = crop_split_from_predictions(val_originals, predicted, size, span_factor)
        result[f"self_crop_x{span_factor:g}"] = evaluate(model, arrays, batch_size, device)[0]
    return result


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    model = HandKeypointPresenceXLModel().to(device, memory_format=torch.channels_last)
    size = model.image_size
    if args.init_weights is not None:
        checkpoint = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "presence_xl" or checkpoint.get("image_size") != size:
            raise ValueError("Initialization checkpoint does not match the XL model architecture")
        model.load_state_dict(checkpoint["model"])

    ipn_rows, ipn_fingerprint = read_samples(args.data, None, None)
    freihand_rows, freihand_fingerprint = read_freihand_train(args.freihand)
    extra_train, extra_val_rows, extra_fingerprint = [], [], None
    if args.extra_data is not None:
        extra_rows, extra_fingerprint = read_samples(args.extra_data, None, None)
        extra_train = extra_rows["train"] * args.extra_repeat
        extra_val_rows = extra_rows["val"]
    rows = {"train": ipn_rows["train"] + freihand_rows + extra_train, "val": ipn_rows["val"]}
    positive_groups = {row["group"] for row in ipn_rows["train"]}
    train_negative, train_negative_rows = read_negative_split(
        args.negatives, "train", size, positive_groups, augment=True,
    )
    val_negative, val_negative_rows = read_negative_split(
        args.negatives, "val", size, {row["group"] for row in ipn_rows["val"]},
    )
    whole_val = load_split(rows["val"], args.data, args.workers, size)
    val_originals = load_originals(rows["val"], args.data, args.workers)
    extra_val_originals, extra_val_whole = [], None
    if extra_val_rows:
        extra_val_originals = load_originals(extra_val_rows, args.extra_data, args.workers)
        extra_val_whole = whole_split(extra_val_originals, size)
    print(f"loading {len(rows['train'])} training originals", flush=True)
    train_originals = load_originals(rows["train"], args.data, args.workers)
    crop_val = fixed_crop_split(val_originals, size, args.eval_crop_factor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * .1)
    combined_fingerprint = hashlib.sha256(
        f"{ipn_fingerprint}:{freihand_fingerprint}:{extra_fingerprint}".encode()).hexdigest()
    report = {
        "architecture": "presence_xl", "device": str(device), "seed": args.seed, "batch": args.batch,
        "image_size": size, "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_images": len(rows["train"]), "ipn_train_images": len(ipn_rows["train"]),
        "freihand_train_images": len(freihand_rows), "val_images": len(rows["val"]),
        "target_train_images": len(extra_train), "target_val_images": len(extra_val_rows),
        "target_data_manifest_sha256": extra_fingerprint, "target_repeat": args.extra_repeat,
        "train_no_hand_frames": len(train_negative_rows), "val_no_hand_frames": len(val_negative_rows),
        "ipn_manifest_sha256": ipn_fingerprint, "freihand_manifest_sha256": freihand_fingerprint,
        "combined_manifest_sha256": combined_fingerprint,
        "label_sources": {"ipn": "Frozen MediaPipe pseudo-labels", "freihand": "Official 3D joints projected to 2D",
                          "target": "Frozen MediaPipe pseudo-labels on recorded calibration rounds"},
        "initialization": "continued from checkpoint" if args.init_weights else "random; no pretrained weights",
        "initialization_checkpoint": str(args.init_weights) if args.init_weights else None,
        "initialization_checkpoint_sha256": sha256(args.init_weights) if args.init_weights else None,
        "pose_loss": "normalized Gaussian spatial target cross-entropy",
        "gaussian_sigma_heatmap_cells": args.sigma_cells,
        "crop_augmentation": {
            "full_frame_probability": args.full_frame_prob,
            "crop_scale_min": args.crop_scale_min, "crop_scale_max": args.crop_scale_max,
            "crop_scale_rule": "log-uniform factor on the annotated hand box longer side",
            "crop_center_shift_fraction": args.crop_shift,
            "horizontal_flip_probability": 0.5,
            "eval_crop_factor": args.eval_crop_factor,
        },
        "checkpoint_selection": f"{args.select_metric} IPN validation PCK@0.2",
        "epochs_requested": args.epochs, "history": [],
    }
    atomic_json(args.output / "metrics.json", report)
    print(json.dumps(report), flush=True)
    rng = torch.Generator().manual_seed(args.seed)
    data_rng = np.random.default_rng(args.seed)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        loss_total = torch.zeros((), device=device)
        batches = 0
        for images, points, visible, _ in iter_batches(train_originals, size, args.batch, data_rng, args):
            count = len(images)
            negative_indices = torch.randint(len(train_negative), (max(1, count // 4),), generator=rng)
            combined = torch.cat((images, train_negative[negative_indices]))
            inputs = model_input(combined.to(device))
            brightness = torch.rand((len(inputs), 1, 1, 1), generator=rng).to(device) * .4 - .2
            inputs.add_(brightness).clamp_(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            logits, presence = model(inputs, return_presence=True)
            pose_loss = gaussian_heatmap_loss(logits[:count], points.to(device), visible.to(device), args.sigma_cells)
            presence_loss = (F.softplus(-presence[:count]).mean() + F.softplus(presence[count:]).mean()) / 2
            loss = pose_loss + presence_loss
            loss.backward()
            optimizer.step()
            loss_total += loss.detach()
            batches += 1
            if batches % 100 == 0:
                print(f"epoch {epoch} batch {batches} loss {float(loss.detach()):.4f}", flush=True)
        scheduler.step()
        scores, predicted = evaluate(model, whole_val, args.batch, device)
        crop_scores, _ = evaluate(model, crop_val, args.batch, device)
        record = {"epoch": epoch, "train_loss": float(loss_total) / batches, **scores,
                  "crop_val": crop_scores, "seconds": round(perf_counter() - start, 2)}
        target_scores = None
        if extra_val_whole is not None:
            target_scores, _ = evaluate(model, extra_val_whole, args.batch, device)
            record["target_val"] = target_scores
        if args.select_metric == "crop":
            selected = crop_scores["pck_at_0.2"]
        elif args.select_metric == "target" and target_scores is not None:
            selected = target_scores["pck_at_0.2"]
        else:
            selected = scores["pck_at_0.2"]
        if selected > best:
            best = selected
            record["presence_gate"] = calibrate(model, whole_val[0], val_negative, args.batch, device)
            report["best"] = record
            weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            atomic_save(args.output / "best.pt", {
                "architecture": "presence_xl", "model": weights, "image_size": size,
                "epoch": epoch, "presence_threshold": record["presence_gate"]["threshold"],
                "pose_loss": "gaussian_kl", "gaussian_sigma_heatmap_cells": args.sigma_cells,
                "initialization": "random" if args.init_weights is None else "continued",
                "training": "crop_scale_jitter_target_distill" if extra_val_whole is not None else "crop_scale_jitter",
                "target_repeat": args.extra_repeat,
            })
            save_preview(args.output / "validation.jpg", whole_val, predicted)
        report["history"].append(record)
        atomic_json(args.output / "metrics.json", report)
        print(json.dumps(record), flush=True)

    checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    summary = {"weights": str(args.output / "best.pt"), "epoch": checkpoint["epoch"],
               "crop_augmentation": report["crop_augmentation"],
               "models": {"crop_trained": evaluate_protocols(
                   model, val_originals, whole_val, size, args.batch, device)}}
    if extra_val_whole is not None:
        summary["target_val"] = {"crop_trained": evaluate_protocols(
            model, extra_val_originals, extra_val_whole, size, args.batch, device)}
    if args.baseline_weights is not None:
        baseline = HandKeypointPresenceXLModel().to(device, memory_format=torch.channels_last)
        baseline_checkpoint = torch.load(args.baseline_weights, map_location="cpu", weights_only=True)
        if baseline_checkpoint.get("architecture") != "presence_xl" or baseline_checkpoint.get("image_size") != size:
            raise ValueError("Baseline checkpoint does not match the XL model architecture")
        baseline.load_state_dict(baseline_checkpoint["model"])
        baseline.eval()
        summary["models"]["baseline"] = evaluate_protocols(
            baseline, val_originals, whole_val, size, args.batch, device)
        if extra_val_whole is not None:
            summary["target_val"]["baseline"] = evaluate_protocols(
                baseline, extra_val_originals, extra_val_whole, size, args.batch, device)
        summary["baseline_weights"] = str(args.baseline_weights)
    (args.output / "eval_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--freihand", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-weights", type=Path)
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--sigma-cells", type=float, default=1.5)
    parser.add_argument("--full-frame-prob", type=float, default=.3)
    parser.add_argument("--crop-scale-min", type=float, default=1.4)
    parser.add_argument("--crop-scale-max", type=float, default=3.0)
    parser.add_argument("--crop-shift", type=float, default=.08)
    parser.add_argument("--eval-crop-factor", type=float, default=1.6)
    parser.add_argument("--extra-data", type=Path, help="Optional extra dataset dir (sample_manifest.jsonl + images)")
    parser.add_argument("--extra-repeat", type=int, default=1)
    parser.add_argument("--select-metric", choices=("crop", "whole", "target"), default="crop")
    train(parser.parse_args())
