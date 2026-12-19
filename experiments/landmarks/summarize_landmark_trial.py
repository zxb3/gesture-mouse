"""Freeze validation-only selection and compare with the existing RGB pipeline."""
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
    specs = [("RGB + box", Path(baseline))] + [(f"Landmarks {variant}", Path(runs) / f"{variant}_seed42")
                                              for variant in ("mean", "temporal")]
    for name, folder in specs:
        config = json.loads((folder / "config.json").read_text())
        val = json.loads((folder / "best_validation.json").read_text())
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        if val["split"] != "val" or [r["epoch"] for r in history] != list(range(1, 51)) or config["epochs"] != 50:
            raise ValueError("Require completed 50-epoch validation experiments")
        configs.append(config)
        best = max(history, key=lambda row: row["val_macro_f1"])
        if abs(best["val_macro_f1"] - val["macro_f1"]) > 1e-10:
            raise ValueError("Selected metric does not match training history")
        evidence.append({"name": name, "checkpoint": str(folder / "best.pt"),
                         "checkpoint_sha256": sha256(folder / "best.pt"), "parameters": config["parameters"],
                         "selected_epoch": best["epoch"], "validation_accuracy": val["accuracy"],
                         "validation_macro_f1": val["macro_f1"],
                         "validation_clips": sum(row["support"] for row in val["per_class"].values()),
                         "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}})
    for key in ("manifest_sha256", "labels", "epochs", "batch", "seed", "clip_length", "optimizer", "learning_rate", "weight_decay"):
        if any(config[key] != configs[0][key] for config in configs):
            raise ValueError(f"Mismatched experimental setting: {key}")
    if {row["validation_clips"] for row in evidence} != {725}:
        raise ValueError("Do not drop missing-landmark validation clips")
    selected = max(evidence[1:], key=lambda row: row["validation_macro_f1"])
    return {"primary_metric": "validation macro-F1", "test_opened_in_trial": False,
            "new_model_ready_for_mouse": False,
            "comparison_scope": "representation and classifier architecture both change; not a one-variable RGB ablation",
            "landmark_estimator": configs[1]["landmark_estimator"], "evidence": evidence,
            "selected_landmark_model": selected,
            "temporal_vs_rgb_macro_f1_delta": evidence[2]["validation_macro_f1"] - evidence[0]["validation_macro_f1"],
            "temporal_vs_mean_macro_f1_delta": evidence[2]["validation_macro_f1"] - evidence[1]["validation_macro_f1"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = summarize(args.baseline, args.runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
