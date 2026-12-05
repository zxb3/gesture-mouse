"""Train a four-class causal mouse preview on manually reviewed, student-derived clips."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ipn_data import sha256
from landmark_features import fingerprint, mirror_features
from landmark_model import LandmarkGestureNet
from mouse_pseudo import LABELS
from train_rgb import atomic_save


class MouseClips(Dataset):
    def __init__(self, features, targets, augment=False):
        self.features, self.targets, self.augment = features, targets, augment

    def __len__(self):return len(self.targets)

    def __getitem__(self, index):
        features = self.features[index].copy()
        if self.augment and random.random() < .5:features = mirror_features(features)
        return torch.from_numpy(features), int(self.targets[index])


def load_dataset(folder):
    metadata = json.loads((folder / "dataset.json").read_text())
    if metadata["schema"] != "reviewed-mouse-clips-v1" or metadata["status"] != "complete" or metadata["labels"] != list(LABELS):
        raise ValueError("Unknown or incomplete mouse dataset")
    if sha256(folder / "clips.npz") != metadata["clips_sha256"] or sha256(folder / "clips.jsonl") != metadata["rows_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    if fingerprint(metadata["pose_pipeline"]) != metadata["pose_pipeline_sha256"]:
        raise ValueError("Invalid student pose fingerprint")
    with np.load(folder / "clips.npz", allow_pickle=False) as data:
        features, targets, splits = data["features"], data["targets"], data["splits"]
    if features.shape != (len(targets), 16, 2, 72) or len(splits) != len(targets) or not np.isfinite(features).all():
        raise ValueError("Invalid mouse feature tensor")
    if not set(splits.tolist()) <= {"train", "val"} or not set(targets.tolist()) <= set(range(4)):
        raise ValueError("Invalid split or class")
    rows = [json.loads(line) for line in (folder / "clips.jsonl").read_text().splitlines()]
    if len(rows) != len(targets):raise ValueError("Row count mismatch")
    owners = {}
    for row, label, split in zip(rows, targets, splits):
        if row["label"] != LABELS[label] or row["split"] != split:raise ValueError("Row class/split mismatch")
        if owners.setdefault(row["group"], split) != split:raise ValueError("Group leakage")
    return metadata, features, targets, splits


def make_model(dropout=.3):
    model = LandmarkGestureNet(classes=4)
    for module in model.modules():
        if isinstance(module, nn.Dropout):module.p = dropout
    return model


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    matrix = np.zeros((4, 4), np.int64)
    for features, targets in loader:
        predicted = model(features.to(device)).argmax(1).cpu().numpy()
        np.add.at(matrix, (targets.numpy(), predicted), 1)
    tp = np.diag(matrix)
    precision = np.divide(tp, matrix.sum(0), out=np.zeros(4), where=matrix.sum(0) != 0)
    recall = np.divide(tp, matrix.sum(1), out=np.zeros(4), where=matrix.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(4), where=precision + recall != 0)
    return {"accuracy": float(tp.sum() / max(1, matrix.sum())), "macro_f1": float(f1.mean()),
            "confusion_matrix": matrix.tolist(), "per_class": {label: {"precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i]), "support": int(matrix[i].sum())} for i, label in enumerate(LABELS)}}


def train(args):
    if args.output.exists():raise FileExistsError("Choose a new training directory")
    torch.set_num_threads(4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    metadata, features, targets, splits = load_dataset(args.data)
    loaders = {}
    for split in ("train", "val"):
        selected = splits == split
        if set(targets[selected].tolist()) != set(range(4)):
            raise ValueError("Require all four classes in both train and validation")
        loaders[split] = DataLoader(MouseClips(features[selected], targets[selected], split == "train"),
                                   batch_size=args.batch, shuffle=split == "train")
    model = make_model(args.dropout).to(args.device)
    counts = np.bincount(targets[splits == "train"], minlength=4)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32, device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    config = {"labels": list(LABELS), "dropout": args.dropout, "seed": args.seed, "epochs": args.epochs,
              "batch": args.batch, "learning_rate": args.lr, "weight_decay": args.weight_decay,
              "clip_length": 16, "sample_ms": 100, "dataset_sha256": sha256(args.data / "dataset.json"),
              "pose_pipeline": metadata["pose_pipeline"], "pose_pipeline_sha256": metadata["pose_pipeline_sha256"],
              "split_scope": metadata["split_scope"], "parameters": sum(p.numel() for p in model.parameters()),
              "model_code_sha256": sha256(Path(__file__)), "landmark_model_sha256": sha256(Path(__file__).with_name("landmark_model.py")),
              "causal_block_sha256": sha256(Path(__file__).with_name("rgb_model.py")),
              "test_opened": False, "deployment_requires_mediapipe": False, "system_input_sent": False}
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = -1.
    for epoch in range(1, args.epochs + 1):
        model.train();total, seen = 0., 0
        for values, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(values.to(args.device)), labels.to(args.device))
            if not torch.isfinite(loss):raise ValueError("Nonfinite mouse loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(), 5.);optimizer.step()
            total += float(loss.detach()) * len(labels);seen += len(labels)
        score = evaluate(model, loaders["val"], args.device)
        if score["macro_f1"] > best:
            best = score["macro_f1"]
            atomic_save({"config": config, "epoch": epoch, "model": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}}, args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(score, indent=2) + "\n")
        row = {"epoch": epoch, "train_loss": total / seen, "val_accuracy": score["accuracy"], "val_macro_f1": score["macro_f1"]}
        with (args.output / "history.jsonl").open("a") as stream:stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True);schedule.step()
    (args.output / "result.json").write_text(json.dumps({"status": "complete", "best_validation_macro_f1": best,
                "checkpoint_sha256": sha256(args.output / "best.pt"), "test_opened": False,
                "continuous_video_false_clicks": "not_measured", "live_mouse_ready": False}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True);parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50);parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0003);parser.add_argument("--weight-decay", type=float, default=.002)
    parser.add_argument("--dropout", type=float, default=.3);parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("Invalid training parameters")
    train(args)
