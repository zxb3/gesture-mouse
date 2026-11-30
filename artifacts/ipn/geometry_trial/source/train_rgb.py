"""Train/evaluate isolated IPN RGB clips; no pretrained or landmark models."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ipn_data import LABELS, MEANINGS, participant_group, sha256
from rgb_model import RGBGestureNet


def encode_box_geometry(record, flip=False):
    """Current detector box only: centered x/y, log scale and observation mask."""
    if record["mode"] != "detected":
        return (0., 0., 0., 0.)
    x1, y1, x2, y2 = record["crop_box"]
    width, height = record["source_size"]
    if width <= 0 or height <= 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid geometry record")
    x = (x1 + x2) / width - 1.
    y = (y1 + y2) / height - 1.
    scale = np.log(np.clip(max(x2 - x1, y2 - y1) / max(width, height), .02, 2.))
    result = (-x if flip else x, y, float(scale), 1.)
    if not all(np.isfinite(result)):
        raise ValueError("Nonfinite box geometry")
    return result


class RGBClips(Dataset):
    def __init__(self, manifest, frames, split, size=160, augment=False, single_frame=False,
                 with_geometry=False):
        all_rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
        groups = {}
        for row in all_rows:
            previous = groups.setdefault(row["group"], row["split"])
            if previous != row["split"]:
                raise ValueError("Participant group appears in multiple partitions")
        self.rows = [row for row in all_rows if row["split"] == split]
        self.frames, self.size, self.augment = Path(frames), size, augment
        self.single_frame = single_frame
        self.geometry = None
        if with_geometry:
            from crop_rgb import cache_metadata
            cache_metadata(frames, sha256(manifest))
            self.geometry = {}
            for line in (Path(frames) / "crop_records.jsonl").read_text().splitlines():
                record = json.loads(line)
                self.geometry[(record["video"], record["frame"])] = encode_box_geometry(record)
        if not self.rows:
            raise ValueError(f"No clips for {split}")
        if len({len(row["frame_indices"]) for row in self.rows}) != 1:
            raise ValueError("Clip lengths must be consistent")
        missing = []
        for row in self.rows:
            participant_group(row["video"])
            if row["label"] != LABELS[row["label_id"]]:
                raise ValueError("Manifest label order differs from the model")
            for index in set(row["frame_indices"]):
                path = self.frames / row["video"] / f"{row['video']}_{index:06d}.jpg"
                if not path.is_file():
                    missing.append(str(path))
                if self.geometry is not None and (row["video"], index) not in self.geometry:
                    raise ValueError("Missing detector trajectory for a sampled frame")
        if missing:
            raise FileNotFoundError(f"{len(missing)} required RGB frames missing; first: {missing[0]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        flip = self.augment and random.random() < .5
        brightness = random.uniform(.8, 1.2) if self.augment else 1.
        images = []
        selected = row["frame_indices"][-1:] if self.single_frame else row["frame_indices"]
        for frame in selected:
            path = self.frames / row["video"] / f"{row['video']}_{frame:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Could not decode {path}")
            image = cv2.cvtColor(cv2.resize(image, (self.size, self.size)), cv2.COLOR_BGR2RGB)
            if flip:
                image = cv2.flip(image, 1)
            images.append(np.clip(image.astype(np.float32) * brightness, 0, 255) / 127.5 - 1.)
        # Flip/brightness are consistent across the entire clip, avoiding artificial flicker.
        label = row["label_id"]
        if flip and label in (LABELS.index("G05"), LABELS.index("G06")):
            label = LABELS.index("G06") if label == LABELS.index("G05") else LABELS.index("G05")
        tensor = torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).copy())
        if self.geometry is not None:
            geometry = np.asarray([self.geometry[(row["video"], frame)] for frame in selected], dtype=np.float32)
            if flip:
                geometry[:, 0] *= -1.
            return tensor, label, torch.from_numpy(geometry)
        return tensor, label


def scores(matrix):
    matrix = np.asarray(matrix)
    true = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diag(matrix)
    precision = np.divide(tp, predicted, out=np.zeros(len(LABELS)), where=predicted != 0)
    recall = np.divide(tp, true, out=np.zeros(len(LABELS)), where=true != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(LABELS)),
                   where=(precision + recall) != 0)
    return {"accuracy": float(tp.sum() / matrix.sum()) if matrix.sum() else 0.,
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist(),
            "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                   "f1": float(f1[i]), "support": int(true[i])}
                          for i, label in enumerate(LABELS)}}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for batch in loader:
        clips, targets = batch[:2]
        geometry = batch[2].to(device) if len(batch) == 3 else None
        output = model(clips.to(device), geometry).argmax(dim=1).cpu().numpy()
        np.add.at(matrix, (targets.numpy(), output), 1)
    return scores(matrix)


def loader(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=args.device.startswith("cuda"))


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def random_state():
    numpy_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                      int(numpy_state[3]), float(numpy_state[4])],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random_state(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    if device.startswith("cuda") and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb/clips.jsonl"))
    parser.add_argument("--frames", type=Path, default=Path("data/ipn_frames"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--input-view", choices=("full", "hand_crop"),
                        help="Training input view; evaluation uses the checkpoint's view by default")
    parser.add_argument("--geometry", action="store_true", help="Add current hand-box trajectory to crop temporal features")
    parser.add_argument("--variant", choices=("frame", "mean", "temporal"), default="temporal")
    parser.add_argument("--imgsz", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--resume", action="store_true", help="Resume an epoch checkpoint in --output")
    parser.add_argument("--max-epochs-this-run", type=int, help="Bound this invocation without changing the experiment's LR schedule")
    args = parser.parse_args()
    if min(args.imgsz, args.epochs, args.batch, args.threads) < 1 or args.workers < 0:
        parser.error("Invalid image size, epochs, batch, workers or threads")
    if args.resume and (args.mode != "train" or not (args.output / "last.pt").is_file()):
        parser.error("--resume requires train mode and --output containing last.pt")
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        parser.error("--max-epochs-this-run must be positive")
    if args.output.exists() and not args.resume:
        parser.error("Choose a new output directory; existing experiment files will not be overwritten")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.mode == "evaluate":
        if not args.checkpoint or not args.checkpoint.is_file():
            parser.error("Evaluation requires --checkpoint selected on validation data")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["manifest_sha256"] != manifest_hash or config["labels"] != list(LABELS):
            parser.error("Checkpoint and evaluation manifest/labels differ")
        view = config.get("input_view", "full")
        if args.input_view is not None and args.input_view != view:
            parser.error("Requested view differs from checkpoint")
        if view == "hand_crop":
            from crop_rgb import cache_metadata
            cache_metadata(args.frames, manifest_hash, config["input_pipeline_sha256"])
        model = RGBGestureNet(variant=config["variant"], use_geometry=config.get("geometry", False))
        model.load_state_dict(checkpoint["model"])
        dataset = RGBClips(args.manifest, args.frames, args.split, config["imgsz"],
                           single_frame=config["variant"] == "frame", with_geometry=config.get("geometry", False))
        result = evaluate(model.to(args.device), loader(dataset, args), args.device)
        args.output.mkdir(parents=True)
        result.update(split=args.split, task="isolated_clip_classification", checkpoint=str(args.checkpoint),
                      checkpoint_sha256=sha256(args.checkpoint), input_view=view, live_interaction="not_measured")
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return
    if args.checkpoint:
        parser.error("Training starts from random initialization; --checkpoint is for evaluate mode")
    view = args.input_view or "full"
    if args.geometry and (view != "hand_crop" or args.variant != "temporal"):
        parser.error("--geometry requires --input-view hand_crop --variant temporal")
    pipeline_hash = None
    if view == "hand_crop":
        from crop_rgb import cache_metadata
        pipeline_hash = cache_metadata(args.frames, manifest_hash)["pipeline_sha256"]
    training = RGBClips(args.manifest, args.frames, "train", args.imgsz, augment=True,
                        single_frame=args.variant == "frame", with_geometry=args.geometry)
    validation = RGBClips(args.manifest, args.frames, "val", args.imgsz,
                          single_frame=args.variant == "frame", with_geometry=args.geometry)
    model = RGBGestureNet(variant=args.variant, use_geometry=args.geometry).to(args.device)
    counts = Counter(row["label_id"] for row in training.rows)
    if set(counts) != set(range(len(LABELS))):
        parser.error("Training partition must contain every label")
    weights = torch.tensor([len(training) / (len(LABELS) * counts[i]) for i in range(len(LABELS))],
                           device=args.device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    config = {"variant": args.variant, "imgsz": args.imgsz, "labels": list(LABELS),
              "meanings": list(MEANINGS), "manifest_sha256": manifest_hash,
              "initialization": ("random RGB network; zero box residual; no pretrained or landmark weights"
                                 if args.geometry else "random; no pretrained or landmark weights"),
              "input": f"{view}_RGB_isolated_clip", "input_view": view,
              "geometry": args.geometry,
              "geometry_encoding": "current observed box cx/cy in [-1,1], log(side/max_dimension), mask; missing=0" if args.geometry else None,
              "input_pipeline_sha256": pipeline_hash, "seed": args.seed,
              "clip_length": len(training.rows[0]["frame_indices"]),
              "input_frames": 1 if args.variant == "frame" else len(training.rows[0]["frame_indices"]),
              "device": args.device,
              "parameters": sum(p.numel() for p in model.parameters()),
              "epochs": args.epochs, "batch": args.batch, "optimizer": "AdamW",
              "learning_rate": .001, "weight_decay": .0005, "torch": str(torch.__version__)}
    first_epoch, history, best_checkpoint, best_validation = 1, [], None, None
    elapsed_offset = 0.
    if args.resume:
        saved = torch.load(args.output / "last.pt", map_location="cpu", weights_only=True)
        if saved["config"].get("geometry", False) != args.geometry:
            parser.error("Resume geometry branch differs")
        if saved["config"].get("input_view", "full") != view or saved["config"].get("input_pipeline_sha256") != pipeline_hash:
            parser.error("Resume input view or preprocessing differs")
        for key in ("variant", "imgsz", "labels", "manifest_sha256", "seed", "epochs", "batch", "clip_length"):
            if saved["config"][key] != config[key]:
                parser.error(f"Resume configuration differs for {key}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        config = saved["config"]
        first_epoch, history = saved["epoch"] + 1, saved["history"]
        elapsed_offset = history[-1]["elapsed_seconds"] if history else 0.
        best_checkpoint, best_validation = saved["best_checkpoint"], saved["best_validation"]
        restore_random_state(saved["random"], args.device)
        # Restore committed best evidence if interruption occurred between file writes.
        if best_checkpoint is not None:
            atomic_save(best_checkpoint, args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(best_validation, indent=2) + "\n")
        (args.output / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
        with (args.output / "resume_log.jsonl").open("a") as stream:
            stream.write(json.dumps({"next_epoch": first_epoch, "device": args.device,
                                     "workers": args.workers, "timestamp_unix": time.time()}) + "\n")
    else:
        args.output.mkdir(parents=True)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        atomic_save({"config": config, "epoch": 0, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "history": [], "best_checkpoint": None, "best_validation": None,
                     "random": random_state()}, args.output / "last.pt")
    best = best_checkpoint["val_macro_f1"] if best_checkpoint else -1.
    started = time.monotonic()
    train_loader, val_loader = loader(training, args, True), loader(validation, args)
    final_epoch = min(args.epochs, first_epoch + args.max_epochs_this_run - 1) if args.max_epochs_this_run else args.epochs
    for epoch in range(first_epoch, final_epoch + 1):
        model.train()
        total, seen = 0., 0
        for batch in train_loader:
            clips, targets = batch[:2]
            geometry = batch[2].to(args.device) if len(batch) == 3 else None
            clips, targets = clips.to(args.device), targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(clips, geometry), targets)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; last completed epoch remains resumable")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(targets)
            seen += len(targets)
        result = evaluate(model, val_loader, args.device)
        row = {"epoch": epoch, "train_loss": total / seen, "val_accuracy": result["accuracy"],
               "val_macro_f1": result["macro_f1"], "elapsed_seconds": elapsed_offset + time.monotonic() - started}
        history.append(row)
        if result["macro_f1"] > best:
            best = result["macro_f1"]
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_checkpoint = {"config": config, "epoch": epoch, "model": state, "val_macro_f1": best}
            best_validation = dict(result, split="val", task="isolated_clip_classification")
            atomic_save(best_checkpoint, args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(best_validation, indent=2) + "\n")
        scheduler.step()
        atomic_save({"config": config, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "history": history, "best_checkpoint": best_checkpoint, "best_validation": best_validation,
                     "random": random_state()}, args.output / "last.pt")
        temporary = args.output / "history.jsonl.tmp"
        temporary.write_text("".join(json.dumps(r) + "\n" for r in history))
        temporary.replace(args.output / "history.jsonl")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
