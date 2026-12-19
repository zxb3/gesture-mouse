"""Train random-initialized gesture classifiers on frozen pretrained landmarks."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from ipn_data import LABELS, MEANINGS, sha256
from landmark_features import load_cache, mirror_features, read_manifest
from landmark_model import LandmarkGestureNet
from train_rgb import atomic_save, evaluate, loader, random_state, restore_random_state


class LandmarkClips(Dataset):
    def __init__(self, manifest, cache, split, augment=False, expected_pipeline=None, ablation=None):
        self.rows = [row for row in read_manifest(manifest) if row["split"] == split]
        if not self.rows:
            raise ValueError("No clips for requested partition")
        self.metadata, data, lookup = load_cache(cache, sha256(manifest), expected_pipeline)
        features = data["features"]
        self.clips = np.stack([features[[lookup[(row["video"], index)] for index in row["frame_indices"]]]
                               for row in self.rows])
        if ablation == "no-angles":
            # Preserve tensor shape, masks, and all raw joint coordinates.
            self.clips[..., 63:68] = 0
        elif ablation == "shuffled-interior":
            if self.clips.shape[1] < 4:
                raise ValueError("Interior shuffling requires at least four frames")
            for row, clip in zip(self.rows, self.clips):
                rng = np.random.default_rng([42, row["segment_id"]])
                order = rng.permutation(len(clip) - 2)
                if np.array_equal(order, np.arange(len(order))):
                    order = np.roll(order, 1)
                # The same clip has a reproducible permutation across all model seeds and epochs.
                clip[1:-1] = clip[1:-1][order]
        self.augment = augment
        self.pipeline_sha = self.metadata["pipeline_sha256"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        features, label = self.clips[index].copy(), self.rows[index]["label_id"]
        if self.augment and random.random() < .5:
            features = mirror_features(features)
            if label in (7, 8):
                label = 15 - label  # G05 <-> G06; click finger identity is unchanged.
        return torch.from_numpy(features), label


def train(args):
    torch.set_num_threads(4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    ablation = getattr(args, "ablation", None)
    training = LandmarkClips(args.manifest, args.cache, "train", augment=True, ablation=ablation)
    validation = LandmarkClips(args.manifest, args.cache, "val", ablation=ablation)
    model = LandmarkGestureNet(args.variant).to(args.device)
    counts = Counter(row["label_id"] for row in training.rows)
    if set(counts) != set(range(14)):
        raise ValueError("Require all original 14 classes")
    weights = torch.tensor([len(training) / (14 * counts[i]) for i in range(14)], device=args.device)
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    config = {"variant": args.variant, "seed": args.seed, "epochs": args.epochs, "batch": args.batch,
              "manifest_sha256": sha256(args.manifest), "pipeline_sha256": training.pipeline_sha,
              "landmark_data_sha256": training.metadata["data_sha256"], "labels": list(LABELS),
              "meanings": list(MEANINGS), "clip_length": training.clips.shape[1], "hands": 2,
              "features_per_hand": 72, "parameters": sum(p.numel() for p in model.parameters()),
              "classifier_initialization": "random; no pretrained gesture classifier",
              "landmark_estimator": training.metadata["pipeline"],
              "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .0005,
              "augmentation": "clip-consistent mirror; swap G05/G06; preserve click identity",
              "device": args.device, "torch": str(torch.__version__), "test_opened": False}
    if ablation is not None:
        config["input_ablation"] = ablation
    history, best_checkpoint, best_validation, first_epoch, elapsed_offset = [], None, None, 1, 0.
    if args.resume:
        saved = torch.load(args.output / "last.pt", map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration changed")
        model.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, first_epoch = saved["history"], saved["epoch"] + 1
        best_checkpoint, best_validation = saved["best_checkpoint"], saved["best_validation"]
        elapsed_offset = history[-1]["elapsed_seconds"] if history else 0.
        restore_random_state(saved["random"], args.device)
        if best_checkpoint:
            atomic_save(best_checkpoint, args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(best_validation, indent=2) + "\n")
    else:
        if args.output.exists():
            raise FileExistsError("Choose a new experiment directory")
        args.output.mkdir(parents=True)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = best_validation["macro_f1"] if best_validation else -1.
    training_loader, validation_loader = loader(training, args, True), loader(validation, args)
    started = time.monotonic()
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        total, seen = 0., 0
        for features, target in training_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features.to(args.device)), target.to(args.device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite landmark training loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(), 5.);optimizer.step()
            total += loss.item() * len(target);seen += len(target)
        score = evaluate(model, validation_loader, args.device)
        row = {"epoch": epoch, "train_loss": total / seen, "val_accuracy": score["accuracy"],
               "val_macro_f1": score["macro_f1"], "elapsed_seconds": elapsed_offset + time.monotonic() - started}
        history.append(row)
        if score["macro_f1"] > best:
            best = score["macro_f1"]
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_checkpoint = {"config": config, "epoch": epoch, "model": state, "val_macro_f1": best}
            best_validation = dict(score, split="val", task="isolated_clip_classification")
            atomic_save(best_checkpoint, args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(best_validation, indent=2) + "\n")
        scheduler.step()
        atomic_save({"config": config, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "history": history, "best_checkpoint": best_checkpoint,
                     "best_validation": best_validation, "random": random_state()}, args.output / "last.pt")
        (args.output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
        print(json.dumps(row), flush=True)
    model.load_state_dict(best_checkpoint["model"])
    fit = {"selected_epoch": best_checkpoint["epoch"], "checkpoint_sha256": sha256(args.output / "best.pt"),
           "test_opened": False, "scores": {}}
    for split in ("train", "val"):
        data = LandmarkClips(args.manifest, args.cache, split, expected_pipeline=training.pipeline_sha, ablation=ablation)
        fit["scores"][split] = evaluate(model, loader(data, args), args.device)
    (args.output / "fit.json").write_text(json.dumps(fit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("mean", "temporal"), default="temporal")
    parser.add_argument("--ablation", choices=("no-angles", "shuffled-interior"),
                        help="Validation experiment that masks angle features or permutes interior frames")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.workers < 0:
        parser.error("Invalid training settings")
    train(args)
