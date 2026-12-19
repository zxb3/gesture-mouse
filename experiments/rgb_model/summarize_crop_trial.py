"""Compare the prespecified hand-crop trial using validation evidence only."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def summarize(baseline, runs, cache):
    evidence = []
    for view, folder in (("full", Path(baseline)), ("hand_crop", Path(runs))):
        for variant in ("frame", "temporal"):
            run = folder / (f"{variant}_seed42" if view == "full" else f"crop_{variant}_seed42")
            val = json.loads((run / "best_validation.json").read_text())
            config = json.loads((run / "config.json").read_text())
            history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
            if val.get("split") != "val" or len(history) != 50 or history[-1]["epoch"] != 50:
                raise ValueError("Require completed 50-epoch runs and validation-only metrics")
            evidence.append({"view": view, "variant": variant, "epochs": len(history),
                             "manifest_sha256": config["manifest_sha256"], "imgsz": config["imgsz"],
                             "seed": config["seed"], "batch": config["batch"],
                             "checkpoint_sha256": sha256(run / "best.pt"),
                             "validation_accuracy": val["accuracy"], "validation_macro_f1": val["macro_f1"],
                             "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}})
    for key in ("manifest_sha256", "imgsz", "seed", "batch"):
        if len({row[key] for row in evidence}) != 1:
            raise ValueError(f"Unmatched experiment setting: {key}")
    original = next(row for row in evidence if row["view"] == "full" and row["variant"] == "temporal")
    cropped = next(row for row in evidence if row["view"] == "hand_crop" and row["variant"] == "temporal")
    return {"primary_metric": "validation macro-F1", "test_opened_in_this_trial": False,
            "new_model_ready_for_mouse": False, "evidence": evidence,
            "temporal_validation_macro_f1_delta": cropped["validation_macro_f1"] - original["validation_macro_f1"],
            "crop_metadata": json.loads((Path(cache) / "crop_manifest.json").read_text())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = summarize(args.baseline, args.runs, args.cache)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
