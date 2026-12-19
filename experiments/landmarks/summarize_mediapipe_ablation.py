"""Verify the nine matched landmark runs and report paired validation results."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from ipn_data import LABELS, sha256

VIEWS = ("full", "no-angles", "shuffled-interior")
SEEDS = (42, 43, 44)


def summarize(root):
    results = {}
    reference = None
    for view in VIEWS:
        rows = []
        for seed in SEEDS:
            run = root / f"{view}_{seed}"
            config = json.loads((run / "config.json").read_text())
            history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
            fit = json.loads((run / "fit.json").read_text())
            validation = fit["scores"]["val"]
            best = max(history, key=lambda row: row["val_macro_f1"])
            ablation = None if view == "full" else view
            if (config["seed"] != seed or config.get("input_ablation") != ablation or config["test_opened"]
                    or fit["test_opened"] or config["parameters"] != 176910 or config["variant"] != "temporal"
                    or config["labels"] != list(LABELS) or config["clip_length"] != 16 or config["epochs"] != 50):
                raise ValueError(f"Unexpected experiment configuration in {run}")
            frozen = {k: v for k, v in config.items() if k not in {"seed", "input_ablation"}}
            if reference is None:
                reference = frozen
            if reference != frozen or reference["landmark_estimator"]["model_sha256"] != (
                    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"):
                raise ValueError(f"Unmatched dataset or settings in {run}")
            if ([row["epoch"] for row in history] != list(range(1, 51)) or best["epoch"] != fit["selected_epoch"]
                    or validation["macro_f1"] != best["val_macro_f1"]
                    or sha256(run / "best.pt") != fit["checkpoint_sha256"]
                    or sum(metrics["support"] for metrics in validation["per_class"].values()) != 725
                    or sum(metrics["support"] for metrics in fit["scores"]["train"]["per_class"].values()) != 3314):
                raise ValueError(f"Incomplete validation evidence in {run}")
            rows.append({"seed": seed, "best_epoch": best["epoch"], "accuracy": validation["accuracy"],
                         "macro_f1": validation["macro_f1"], "checkpoint_sha256": fit["checkpoint_sha256"],
                         "G01": validation["per_class"]["G01"]["f1"], "G02": validation["per_class"]["G02"]["f1"]})
        metrics = {}
        for key in ("accuracy", "macro_f1", "G01", "G02"):
            values = [row[key] for row in rows]
            metrics[key] = {"mean": mean(values), "sample_std": stdev(values)}
        results[view] = {"by_seed": rows, "metrics": metrics}
    return {"status": "complete", "scope": "725 isolated IPN validation clips; validation-selected checkpoint per run",
            "train_clips": 3314, "validation_clips": 725, "test_opened": False, "configuration": reference,
            "variants": results, "release_checkpoint": "full_42", "release_seed_policy": "seed 42 fixed before training",
            "ablation_protocol": {"no-angles": "zero columns 63:68 in train and val; all joint coordinates preserved",
                                  "shuffled-interior": "fixed label-independent permutation of frames 1..14 (zero-based) per clip; first and last retained; train and val"},
            "live_camera_accuracy": "not_measured"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    result = summarize(args.runs)
    (args.runs / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: scores["metrics"] for name, scores in result["variants"].items()}))
