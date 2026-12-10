"""Train a hand-only heatmap CNN from random initialization on IPN frames."""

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
    FINGERTIPS, IMAGE_SIZE, NUM_JOINTS, STRIDE, HandKeypointModel,
    decode_heatmaps, draw_skeleton, letterbox, model_input,
)


def read_samples(root, train_limit, val_limit):
    manifest = root / "sample_manifest.jsonl"
    contents = manifest.read_bytes()
    samples = {"train": [], "val": []}
    for line in contents.splitlines():
        sample = json.loads(line)
        if len(sample["hands"]) == 1:
            samples[sample["pose_split"]].append(sample)
    people = {split: {sample["group"] for sample in rows} for split, rows in samples.items()}
    if people["train"] & people["val"]:
        raise ValueError("A subject appears in both splits")
    for split, limit in (("train", train_limit), ("val", val_limit)):
        if limit:
            samples[split] = sorted(
                samples[split], key=lambda row: hashlib.sha256(row["sample_id"].encode()).digest()
            )[:limit]
        if not samples[split]:
            raise ValueError(f"Empty {split} split")
    return samples, hashlib.sha256(contents).hexdigest()


def load_sample(sample, root, image_size=IMAGE_SIZE):
    path = root / sample["image"]
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    rgb, scale, offset = letterbox(bgr, image_size)
    height, width = bgr.shape[:2]
    hand = sample["hands"][0]
    xy = np.asarray(hand["xy"], np.float32) * np.array((width, height), np.float32) * scale + offset
    visible = np.asarray(hand["visibility"]) > 0
    box_side = np.max(np.asarray(hand["bbox"][2:], np.float32) * (width, height) * scale)
    if xy.shape != (NUM_JOINTS, 2) or not np.isfinite(xy).all() or box_side <= 0:
        raise ValueError(f"Invalid hand annotation for {path}")
    return rgb, xy, visible, box_side


def load_split(rows, root, workers, image_size=IMAGE_SIZE):
    images = np.empty((len(rows), image_size, image_size, 3), np.uint8)
    points = np.empty((len(rows), NUM_JOINTS, 2), np.float32)
    visible = np.empty((len(rows), NUM_JOINTS), bool)
    box_sides = np.empty(len(rows), np.float32)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, sample in enumerate(executor.map(lambda row: load_sample(row, root, image_size), rows)):
            images[index], points[index], visible[index], box_sides[index] = sample
    return tuple(torch.from_numpy(array) for array in (images, points, visible, box_sides))


def heatmap_loss(logits, points, visible):
    width = logits.shape[-1]
    cells = (points / STRIDE).floor().long().clamp_(0, width - 1)
    targets = cells[..., 1] * width + cells[..., 0]
    loss = F.cross_entropy(logits.flatten(2).transpose(1, 2), targets, reduction="none")
    return (loss * visible).sum() / visible.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(model, arrays, batch_size, device):
    model.eval()
    all_distances = []
    predicted = []
    for images, points, visible, box_sides in zip(*(array.split(batch_size) for array in arrays)):
        xy = decode_heatmaps(model(model_input(images.to(device)))).cpu()
        distance = (xy - points).norm(dim=-1) / box_sides[:, None]
        all_distances.append(distance.masked_fill(~visible, torch.nan))
        predicted.append(xy)
    distances = torch.cat(all_distances)
    joints = distances[distances.isfinite()]
    tips = distances[:, FINGERTIPS]
    tips = tips[tips.isfinite()]
    scores = {
        "mean_error_box_normalized": float(joints.mean()),
        "pck_at_0.1": float((joints <= .1).float().mean()),
        "pck_at_0.2": float((joints <= .2).float().mean()),
        "fingertip_pck_at_0.2": float((tips <= .2).float().mean()),
        "visible_joints": joints.numel(),
        "visible_fingertips": tips.numel(),
    }
    return scores, torch.cat(predicted)


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def atomic_save(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_preview(path, arrays, predicted):
    images, points, _, _ = arrays
    indices = np.linspace(0, len(images) - 1, min(len(images), 8), dtype=int)
    tiles = []
    for index in indices:
        bgr = cv2.cvtColor(images[index].numpy(), cv2.COLOR_RGB2BGR)
        comparison = []
        for text, xy in (("Pseudo-label", points[index]), ("CNN prediction", predicted[index])):
            image = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            image = draw_skeleton(image, 2 * xy.numpy() + .5)
            cv2.rectangle(image, (0, 0), (256, 23), (20, 25, 30), -1)
            cv2.putText(image, text, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
            comparison.append(image)
        tiles.append(np.hstack(comparison))
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[index:index + 2]) for index in range(0, len(tiles), 2)])
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not save {path}")


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    rows, fingerprint = read_samples(args.data, args.max_train, args.max_val)
    data = {split: load_split(items, args.data, args.workers) for split, items in rows.items()}
    model = HandKeypointModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0002)
    initial, _ = evaluate(model, data["val"], args.batch, device)
    report = {
        "train_images": len(rows["train"]), "val_images": len(rows["val"]),
        "train_subjects": len({row["group"] for row in rows["train"]}),
        "val_subjects": len({row["group"] for row in rows["val"]}),
        "label_origin": "MediaPipe pseudo-labels for IPN", "manifest_sha256": fingerprint,
        "initialization": "random", "device": str(device), "image_size": IMAGE_SIZE,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seed": args.seed, "epochs_requested": args.epochs, "batch": args.batch,
        "pck_normalizer": "longer side of the annotated hand box", "initial": initial,
        "history": [],
    }
    print(json.dumps(report), flush=True)
    atomic_json(args.output / "metrics.json", report)
    rng = torch.Generator().manual_seed(args.seed)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        training_loss = torch.zeros((), device=device)
        batches = torch.randperm(len(rows["train"]), generator=rng).split(args.batch)
        for batch_number, indices in enumerate(batches):
            images, points, visible = (array[indices] for array in data["train"][:3])
            if torch.rand((), generator=rng) < .5:
                images = images.flip((2,))
                points[..., 0] = IMAGE_SIZE - 1 - points[..., 0]
            images = model_input(images.to(device))
            brightness = float(torch.rand((), generator=rng)) * .3 - .15
            images.add_(brightness).clamp_(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = heatmap_loss(model(images), points.to(device), visible.to(device))
            loss.backward()
            optimizer.step()
            training_loss += loss.detach()
            if (batch_number + 1) % 100 == 0:
                print(f"epoch {epoch} batch {batch_number + 1}/{len(batches)} loss {float(loss.detach()):.4f}", flush=True)
        scheduler.step()
        scores, predicted = evaluate(model, data["val"], args.batch, device)
        record = {"epoch": epoch, "train_loss": float(training_loss) / len(batches), **scores,
                  "seconds": round(perf_counter() - start, 2)}
        report["history"].append(record)
        if scores["pck_at_0.2"] > best:
            best = scores["pck_at_0.2"]
            report["best_epoch"] = epoch
            report["best"] = record
            weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            atomic_save(args.output / "best.pt", {"model": weights, "image_size": IMAGE_SIZE, "epoch": epoch})
            save_preview(args.output / "validation.jpg", data["val"], predicted)
        atomic_json(args.output / "metrics.json", report)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-val", type=int)
    train(parser.parse_args())
