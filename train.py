import argparse
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate a hand-gesture YOLO detector")
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained .pt weights or an Ultralytics model .yaml")
    parser.add_argument("--device", default="", help="Use cpu, mps, or an assigned CUDA index such as 0")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("runs/gesture_mouse"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume --model last.pt after interruption")
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.epochs) < 1 or args.workers < 0:
        parser.error("imgsz, batch and epochs must be positive; workers must be non-negative")
    if not args.data.is_file():
        parser.error(f"Dataset config does not exist: {args.data}")
    if args.mode == "evaluate" and not Path(args.model).is_file():
        parser.error("Evaluation requires a local trained checkpoint passed with --model")
    run_name = args.name or args.mode
    if args.resume and (args.mode != "train" or not Path(args.model).is_file()):
        parser.error("--resume requires train mode and a local last.pt checkpoint")
    if args.mode == "train" and not args.resume and (args.project / run_name).exists():
        parser.error(f"Training run exists; choose a new --name: {args.project / run_name}")
    if args.mode == "evaluate" and (args.project / run_name).exists():
        parser.error(f"Evaluation run exists; choose a new --name: {args.project / run_name}")

    from ultralytics import YOLO

    model = YOLO(args.model, task="detect")
    environment = {"python": sys.version, "platform": platform.platform(),
                   "packages": {name: version(name) for name in ("torch", "torchvision", "ultralytics")}}
    options = dict(
        data=str(args.data.resolve()), imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, project=str(args.project.resolve()),
        name=run_name, plots=not args.no_plots,
    )
    if args.mode == "train":
        model.train(**options, epochs=args.epochs, seed=args.seed, amp=not args.no_amp,
                    resume=args.resume, optimizer="AdamW", lr0=0.001, lrf=0.01,
                    weight_decay=0.0005, patience=15, cos_lr=True, close_mosaic=10,
                    deterministic=True)
        (model.trainer.save_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8")
        print(f"Best checkpoint: {model.trainer.best}")
        return

    results = model.val(**options, split=args.split)
    box = results.box
    metrics = {
        "split": args.split,
        "checkpoint": str(Path(args.model).resolve()),
        "imgsz": args.imgsz,
        "device": args.device,
        "environment": environment,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "speed_ms_per_image": {name: float(value) for name, value in results.speed.items()},
        "per_class": {},
    }
    import torch
    metrics["hardware"] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "parameters": sum(p.numel() for p in model.model.parameters()),
    }
    for metric_index, class_index in enumerate(box.ap_class_index):
        precision, recall, map50, mean_ap = box.class_result(metric_index)
        metrics["per_class"][model.names[int(class_index)]] = {
            "precision": float(precision), "recall": float(recall),
            "map50": float(map50), "map50_95": float(mean_ap),
        }
    report = results.save_dir / "metrics.json"
    report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Metrics: {report}")


if __name__ == "__main__":
    main()
