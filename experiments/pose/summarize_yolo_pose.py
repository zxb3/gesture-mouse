"""Compare matched 2D action pipelines without opening the IPN test set."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def summarize(baseline, runs):
    evidence, configs = [], []
    for name, run in (("MediaPipe 3D", Path(baseline)), ("MediaPipe 2D", Path(runs) / "mp_2d_tcn"),
                      ("YOLO-Pose 2D", Path(runs) / "yolo_2d_tcn")):
        config = json.loads((run / "config.json").read_text())
        val = json.loads((run / "best_validation.json").read_text())
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        if val["split"] != "val" or [row["epoch"] for row in history] != list(range(1, 51)):
            raise ValueError("Require complete 50-epoch validation runs")
        count = sum(row["support"] for row in val["per_class"].values())
        if count != 725:raise ValueError("Keep every validation clip, including missed hands")
        configs.append(config)
        evidence.append({"name": name, "validation_accuracy": val["accuracy"], "validation_macro_f1": val["macro_f1"],
                         "validation_clips": count, "checkpoint_sha256": sha256(run / "best.pt"),
                         "parameters": config["parameters"],
                         "selected_epoch": max(history, key=lambda row: row["val_macro_f1"])["epoch"],
                         "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}})
    for key in ("manifest_sha256", "labels", "variant", "batch", "epochs", "seed", "clip_length", "parameters"):
        if any(config[key] != configs[0][key] for config in configs):raise ValueError(f"Mismatched {key}")
    return {"primary_metric": "IPN validation macro-F1", "test_opened": False, "evidence": evidence,
            "new_model_ready_for_mouse": False, "deployment_requires_mediapipe": False,
            "yolo_vs_mp_2d_macro_f1_delta": evidence[2]["validation_macro_f1"] - evidence[1]["validation_macro_f1"],
            "pose_result": json.loads((Path(runs) / "pose_result.json").read_text())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True);parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    report = summarize(args.baseline, args.runs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
