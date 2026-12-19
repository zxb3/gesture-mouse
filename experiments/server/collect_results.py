"""Collect auditable experiment evidence without estimating missing measurements."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import shutil

import yaml


def collect(root):
    project = root / "runs/gesture_mouse"
    data = root / "data/gesture_yolo"
    summary = json.loads((data / "dataset_summary.json").read_text(encoding="utf-8"))
    source = json.loads((data / "source.json").read_text(encoding="utf-8"))
    manifest = [json.loads(row) for row in (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({row["image"] for row in manifest}) != len(manifest):
        raise ValueError("Duplicate images in the saved manifest")
    subjects = {split: {row["subject"] for row in manifest if row["split"] == split}
                for split in ("train", "val", "test")}
    if any(subjects[a] & subjects[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Person overlap in the saved manifest")
    for split, people in subjects.items():
        expected = summary["splits"][split]
        if (len(people) != expected["subjects"] or
                sum(row["split"] == split for row in manifest) != sum(expected["images"].values())):
            raise ValueError(f"Dataset summary disagrees with manifest: {split}")
    runs = []
    for size in (416, 320):
        folder = project / f"yolo11n_{size}"
        with (folder / "results.csv").open(encoding="utf-8") as stream:
            history = [{key.strip(): float(value) for key, value in row.items()}
                       for row in csv.DictReader(stream)]
        args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8"))
        run = {"name": folder.name, "imgsz": size, "epochs_completed": len(history),
               "training_seconds": history[-1]["time"], "history": history,
               "args": args,
               "environment": json.loads((folder / "environment.json").read_text(encoding="utf-8")),
               "validation": json.loads((project / f"yolo11n_{size}_val/metrics.json").read_text(encoding="utf-8")),
               "test": json.loads((project / f"yolo11n_{size}_test/metrics.json").read_text(encoding="utf-8"))}
        run["checkpoint_sha256"] = hashlib.sha256((folder / "weights/best.pt").read_bytes()).hexdigest()
        if run["validation"]["split"] != "val" or run["test"]["split"] != "test":
            raise ValueError(f"Evaluation split mismatch for {folder.name}")
        benchmark_file = root / f"runs/windows_{size}.json"
        run["windows_benchmark"] = json.loads(benchmark_file.read_text(encoding="utf-8")) if benchmark_file.exists() else None
        runs.append(run)
    settings = ("data", "model", "seed", "epochs", "batch", "optimizer", "lr0", "lrf",
                "weight_decay", "cos_lr", "close_mosaic", "patience", "deterministic")
    for key in settings:
        if runs[0]["args"].get(key) != runs[1]["args"].get(key):
            raise ValueError(f"Inconsistent comparison setting: {key}")
    benchmarks = [run["windows_benchmark"] for run in runs]
    if all(benchmarks):
        for key in ("images", "device", "threads", "warmup_frames", "measured_frames", "platform", "file_cache"):
            if benchmarks[0][key] != benchmarks[1][key]:
                raise ValueError(f"Inconsistent Windows benchmark: {key}")
    return {"dataset": summary, "source": source, "subject_overlap": 0,
            "selection": json.loads((project / "selection.json").read_text(encoding="utf-8")),
            "runs": runs, "live_interaction": {"status": "not_measured",
                "reason": "Requires the user's live camera and manually verified task outcomes"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path("artifacts/experiments.json"))
    args = parser.parse_args()
    result = collect(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    provenance = args.output.parent / "dataset"
    provenance.mkdir(exist_ok=True)
    for filename in ("dataset.yaml", "dataset_summary.json", "manifest.jsonl", "source.json"):
        shutil.copy2(args.root / "data/gesture_yolo" / filename, provenance / filename)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Validated experiment evidence: {args.output.resolve()}")
