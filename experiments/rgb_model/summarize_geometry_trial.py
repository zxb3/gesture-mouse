"""Compare box geometry against the frozen crop-only temporal validation run."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def summarize(baseline, run):
    evidence, configs = [], []
    for name, folder in (("crop_only", Path(baseline)), ("crop_and_geometry", Path(run))):
        config = json.loads((folder / "config.json").read_text())
        val = json.loads((folder / "best_validation.json").read_text())
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        if val.get("split") != "val" or [row["epoch"] for row in history] != list(range(1, 51)):
            raise ValueError("Require completed 50-epoch runs and validation-only metrics")
        if config["variant"] != "temporal" or config["input_view"] != "hand_crop":
            raise ValueError("Require crop temporal models")
        if bool(config.get("geometry", False)) != (name == "crop_and_geometry"):
            raise ValueError("Geometry branch differs from the prespecified comparison")
        configs.append(config)
        best_epoch = max(history, key=lambda row: row["val_macro_f1"])
        if abs(best_epoch["val_macro_f1"] - val["macro_f1"]) > 1e-10:
            raise ValueError("Best validation evidence does not match history")
        evidence.append({"name": name, "checkpoint_sha256": sha256(folder / "best.pt"),
                         "selected_epoch": best_epoch["epoch"], "parameters": config["parameters"],
                         "validation_accuracy": val["accuracy"], "validation_macro_f1": val["macro_f1"],
                         "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}})
    matched = ("manifest_sha256", "input_pipeline_sha256", "labels", "imgsz", "seed", "batch",
               "epochs", "clip_length", "optimizer", "learning_rate", "weight_decay")
    for key in matched:
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Unmatched experiment setting: {key}")
    extra_parameters = evidence[1]["parameters"] - evidence[0]["parameters"]
    if extra_parameters != 512:
        raise ValueError("Expected only a 4-to-128 geometry projection")
    return {"primary_metric": "validation macro-F1", "test_opened_in_this_trial": False,
            "new_model_ready_for_mouse": False, "matched_settings": {key: configs[0][key] for key in matched},
            "extra_parameters": extra_parameters, "evidence": evidence,
            "validation_macro_f1_delta": evidence[1]["validation_macro_f1"] - evidence[0]["validation_macro_f1"],
            "click_f1_delta": {label: evidence[1]["click_f1"][label] - evidence[0]["click_f1"][label]
                               for label in ("G01", "G02")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = summarize(args.baseline, args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
