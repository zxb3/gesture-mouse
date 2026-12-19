"""Train the larger single-hand pose model with reviewed no-hand frames."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))


_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from hand_keypoint_model import HandKeypointPresenceModel, letterbox, model_input
from ipn_data import sha256
from train_hand_keypoints import atomic_json, atomic_save, evaluate, heatmap_loss, load_split, read_samples, save_preview


def read_negative_split(path, split, image_size, positive_groups=None, augment=False):
    manifest = json.loads(path.read_bytes())
    rows = [row for row in manifest["negatives"] if row["split"] == split]
    if not rows:
        raise ValueError(f"No reviewed no-hand examples for {split}")
    images = []
    for row in rows:
        if positive_groups is not None and row["group"] not in positive_groups:
            raise ValueError(f"No-hand subject outside the positive {split} split")
        image_path = Path(row["image"])
        if sha256(image_path) != row["image_sha256"]:
            raise ValueError(f"No-hand frame changed: {image_path}")
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Cannot read {image_path}")
        images.append(letterbox(bgr, image_size)[0])
        if augment:
            height, width = bgr.shape[:2]
            dy, dx = height // 10, width // 10
            for top, left in ((0, 0), (dy, 0), (0, dx), (dy, dx)):
                crop = bgr[top:top + height - dy, left:left + width - dx]
                images.append(letterbox(crop, image_size)[0])
    return torch.from_numpy(np.stack(images)), rows


@torch.inference_mode()
def presence_scores(model, images, batch, device):
    model.eval()
    probabilities = []
    for group in images.split(batch):
        _, logits = model(model_input(group.to(device)), return_presence=True)
        probabilities.append(logits.sigmoid().cpu())
    return torch.cat(probabilities)


def calibrate(model, positives, negatives, batch, device):
    positive = presence_scores(model, positives, batch, device)
    negative = presence_scores(model, negatives, batch, device)
    threshold = torch.quantile(positive, .05, interpolation="lower")
    return {
        "threshold": float(threshold), "validation_positive_frames": positive.numel(),
        "validation_positive_accepted": int((positive >= threshold).sum()),
        "validation_no_hand_frames": negative.numel(),
        "validation_no_hand_false_positives": int((negative >= threshold).sum()),
    }


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    model = HandKeypointPresenceModel().to(device, memory_format=torch.channels_last)
    size = model.image_size
    rows, fingerprint = read_samples(args.data, None, None)
    train_negative, train_negative_rows = read_negative_split(
        args.negatives, "train", size, {row["group"] for row in rows["train"]}, augment=True,
    )
    val_negative, val_negative_rows = read_negative_split(
        args.negatives, "val", size, {row["group"] for row in rows["val"]},
    )
    data = {split: load_split(items, args.data, args.workers, size) for split, items in rows.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    report = {
        "architecture": "presence", "device": str(device), "seed": args.seed, "batch": args.batch,
        "image_size": size, "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_images": len(rows["train"]), "val_images": len(rows["val"]),
        "train_no_hand_frames": len(train_negative_rows), "val_no_hand_frames": len(val_negative_rows),
        "manifest_sha256": fingerprint, "no_hand_manifest_sha256": sha256(args.negatives),
        "label_origin": "Frozen MediaPipe poses and visually reviewed no-hand frames from IPN",
        "threshold_rule": "largest threshold retaining at least 95 percent of pose validation frames",
        "epochs_requested": args.epochs, "history": [],
    }
    atomic_json(args.output / "metrics.json", report)
    print(json.dumps(report), flush=True)
    rng = torch.Generator().manual_seed(args.seed)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        loss_total = torch.zeros((), device=device)
        batches = torch.randperm(len(rows["train"]), generator=rng).split(args.batch)
        for batch_number, indices in enumerate(batches, 1):
            images, points, visible = (array[indices] for array in data["train"][:3])
            count = len(images)
            negative_indices = torch.randint(len(train_negative), (max(1, count // 4),), generator=rng)
            combined = torch.cat((images, train_negative[negative_indices]))
            if torch.rand((), generator=rng) < .5:
                combined = combined.flip((2,))
                points[..., 0] = size - 1 - points[..., 0]
            inputs = model_input(combined.to(device))
            brightness = torch.rand((len(inputs), 1, 1, 1), generator=rng).to(device) * .4 - .2
            inputs.add_(brightness).clamp_(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            logits, presence = model(inputs, return_presence=True)
            pose_loss = heatmap_loss(logits[:count], points.to(device), visible.to(device))
            presence_loss = (F.softplus(-presence[:count]).mean() + F.softplus(presence[count:]).mean()) / 2
            loss = pose_loss + presence_loss
            loss.backward()
            optimizer.step()
            loss_total += loss.detach()
            if batch_number % 100 == 0:
                print(f"epoch {epoch} batch {batch_number}/{len(batches)} loss {float(loss.detach()):.4f}", flush=True)
        scheduler.step()
        scores, predicted = evaluate(model, data["val"], args.batch, device)
        record = {"epoch": epoch, "train_loss": float(loss_total) / len(batches), **scores,
                  "seconds": round(perf_counter() - start, 2)}
        if scores["pck_at_0.2"] > best:
            best = scores["pck_at_0.2"]
            record["presence_gate"] = calibrate(model, data["val"][0], val_negative, args.batch, device)
            report["best"] = record
            weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            atomic_save(args.output / "best.pt", {
                "architecture": "presence", "model": weights, "image_size": size, "epoch": epoch,
                "presence_threshold": record["presence_gate"]["threshold"],
            })
            save_preview(args.output / "validation.jpg", data["val"], predicted)
        report["history"].append(record)
        atomic_json(args.output / "metrics.json", report)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
