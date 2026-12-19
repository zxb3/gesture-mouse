"""Compare domain-adapted pose with the frozen no-adaptation and MP-2D references."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def main(args):
    previous = json.loads(args.previous.read_text())
    val = json.loads((args.run / "best_validation.json").read_text())
    config = json.loads((args.run / "config.json").read_text())
    history = [json.loads(line) for line in (args.run / "history.jsonl").read_text().splitlines()]
    if val["split"] != "val" or [row["epoch"] for row in history] != list(range(1, 51)):
        raise ValueError("Require complete validation run")
    if sum(row["support"] for row in val["per_class"].values()) != 725:raise ValueError("Keep all action validation clips")
    evidence = [previous["evidence"][1], previous["evidence"][2]]
    evidence.append({"name": "YOLO-Pose domain adapted", "validation_accuracy": val["accuracy"],
                     "validation_macro_f1": val["macro_f1"], "validation_clips": 725,
                     "checkpoint_sha256": sha256(args.run / "best.pt"), "parameters": config["parameters"],
                     "selected_epoch": max(history, key=lambda row: row["val_macro_f1"])["epoch"],
                     "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}})
    if {row["parameters"] for row in evidence} != {176910}:raise ValueError("Classifier architecture mismatch")
    result = {"primary_metric": "IPN validation macro-F1", "test_opened": False, "evidence": evidence,
              "pose_result": json.loads(args.pose_result.read_text()), "new_model_ready_for_mouse": False,
              "deployment_requires_mediapipe": False,
              "adaptation_macro_f1_delta": evidence[2]["validation_macro_f1"] - evidence[1]["validation_macro_f1"],
              "comparison_note": "original TRAIN-only pose adaptation plus fixed public replay; unchanged outer action validation"}
    if args.output.exists():raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "run", "pose-result", "output"):parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
