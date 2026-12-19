"""Measure batch-one inference on the same ordered local images for both models."""
import argparse
import json
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads, args.limit, args.warmup, args.imgsz) < 1:
        parser.error("threads, limit, warmup and imgsz must be positive")
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:args.limit]
    if not files or not args.weights.is_file():
        parser.error("Local weights and a nonempty image directory are required")
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    model = YOLO(str(args.weights))
    # Give both runs the same warm filesystem-cache conditions.
    for file in files:
        file.read_bytes()
    def predict(frame):
        return model.predict(frame, imgsz=args.imgsz, device=args.device, verbose=False)

    # Synchronize accelerator work so elapsed time includes its execution.
    def synchronize():
        if str(args.device).startswith("xpu"):
            torch.xpu.synchronize()
        elif args.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()

    for i in range(args.warmup):
        predict(cv2.imread(str(files[i % len(files)])))
    synchronize()
    elapsed_ms = []
    start = perf_counter()
    for file in files:
        frame = cv2.imread(str(file))
        if frame is None:
            raise ValueError(f"Cannot decode {file}")
        synchronize()
        before = perf_counter()
        predict(frame)
        synchronize()
        elapsed_ms.append((perf_counter() - before) * 1000)
    duration = perf_counter() - start
    report = {
        "platform": platform.platform(), "processor": cpu_name(),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "device": args.device, "threads": args.threads, "imgsz": args.imgsz,
        "weights": str(args.weights.resolve()), "images": [p.name for p in files],
        "warmup_frames": args.warmup, "measured_frames": len(files),
        "file_cache": "All measured files read once before model warmup",
        "prediction_ms": {"mean": mean(elapsed_ms), "median": median(elapsed_ms),
                          "p95": percentile(elapsed_ms, 0.95)},
        "pipeline_fps": len(files) / duration,
        "prediction_samples_ms": elapsed_ms,
        "scope": "Image decoding plus batch-one prediction, without camera, display or OS mouse calls",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"images", "prediction_samples_ms"}}, indent=2))


if __name__ == "__main__":
    main()
