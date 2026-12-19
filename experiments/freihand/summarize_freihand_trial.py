"""Compare matched 14-class TCNs after independent pose supervision and IPN adaptation."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from fetch_freihand import atomic_json
from ipn_data import sha256


def action_evidence(path, name):
    val = json.loads((path / "best_validation.json").read_text())
    config = json.loads((path / "config.json").read_text())
    history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
    if [row["epoch"] for row in history] != list(range(1, 51)) or sum(row["support"] for row in val["per_class"].values()) != 725:
        raise ValueError("Require 50 complete epochs and all 725 action validation clips")
    if config["parameters"] != 176910:raise ValueError("Matched TCN architecture changed")
    return {"name": name, "validation_accuracy": val["accuracy"], "validation_macro_f1": val["macro_f1"],
            "validation_clips": 725, "checkpoint_sha256": sha256(path / "best.pt"), "parameters": config["parameters"],
            "selected_epoch": max(history, key=lambda row: row["val_macro_f1"])["epoch"],
            "click_f1": {label: val["per_class"][label]["f1"] for label in ("G01", "G02")}}


def main(args):
    prior = json.loads(args.previous.read_text())
    direct = action_evidence(args.runs / "fh_only_tcn", "FreiHAND pose, without IPN adaptation")
    adapted = action_evidence(args.runs / "yolo_2d_tcn", "FreiHAND pose + matched IPN adaptation")
    result = {"primary_metric": "IPN validation macro-F1", "test_opened": False,
              "evidence": [prior["evidence"][0], prior["evidence"][2], adapted], "extra_evidence": [direct],
              "pose_result": json.loads((args.runs / "pose_domain_result.json").read_text()),
              "freihand_pose_result": json.loads((args.runs / "pose_freihand_result.json").read_text()),
              "freihand_pose_after_domain": json.loads((args.runs / "freihand_after_domain.json").read_text()),
              "macro_f1_delta_vs_previous_domain": adapted["validation_macro_f1"] - prior["evidence"][2]["validation_macro_f1"],
              "comparison_note": "Only pose supervision sequence changes; original IPN adaptation dataset/hyperparameters, features and 50-epoch TCN settings retained",
              "deployment_requires_mediapipe": False, "new_model_ready_for_mouse": False,
              "expanded_23040_ipn_dataset_used": False}
    atomic_json(args.runs / "freihand_comparison.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True);parser.add_argument("--runs", type=Path, default=Path("runs"))
    main(parser.parse_args())
