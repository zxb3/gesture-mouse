"""Export the validation-selected RGB checkpoint for preview, with its contract."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import torch

from crop_rgb import cache_metadata
from ipn_data import sha256


def export(geometry, output):
    root = Path(__file__).resolve().parents[2]
    comparison = json.loads((geometry / "runs/geometry_comparison.json").read_text())
    if comparison["test_opened_in_this_trial"] or comparison["new_model_ready_for_mouse"]:
        raise ValueError("Expected a validation-only experimental result")
    sources = {"crop_only": root / "artifacts/ipn/crop_trial/v2/runs/crop_temporal_seed42",
               "crop_and_geometry": geometry / "runs/geometry_temporal_seed42"}
    selected = max(comparison["evidence"], key=lambda row: row["validation_macro_f1"])
    folder = sources[selected["name"]]
    checkpoint = folder / "best.pt"
    if sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Frozen selected checkpoint changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = json.loads((folder / "config.json").read_text())
    if saved["config"] != config:
        raise ValueError("Checkpoint configuration differs from exported evidence")
    metadata = root / "artifacts/ipn/crop_trial/v2/crop_manifest.json"
    cache_metadata(metadata.parent, config["manifest_sha256"], config["input_pipeline_sha256"])
    fit_path = (geometry / "runs/geometry_fit.json" if selected["name"] == "crop_and_geometry"
                else root / "artifacts/ipn/crop_trial/v2/runs/crop_temporal_fit.json")
    fit = json.loads(fit_path.read_text())
    if fit["checkpoint_sha256"] != selected["checkpoint_sha256"] or fit["test_opened"]:
        raise ValueError("Fit diagnostic differs from the selected checkpoint")
    if output.exists():
        raise FileExistsError("Choose a new export directory; do not overwrite a frozen export")
    output.mkdir(parents=True)
    shutil.copyfile(checkpoint, output / "classifier.pt")
    shutil.copyfile(metadata, output / "crop_manifest.json")
    card = {"status": "experimental_preview_only", "system_mouse_input_enabled": False,
            "selected_utc": datetime.now(timezone.utc).isoformat(),
            "selection_metric": "validation macro-F1", "selected_candidate": selected["name"],
            "test_used_for_this_selection": False, "checkpoint_sha256": sha256(output / "classifier.pt"),
            "selected_epoch": saved["epoch"], "configuration": config,
            "validation": selected, "fit_diagnostic": fit, "comparison": comparison,
            "dataset": "IPN Hand original 320x240 RGB, CC-BY-4.0; https://gibranbenitez.github.io/IPN_Hand/",
            "architecture": "project CNN + causal TCN, random initialization; standard convolution methods",
            "localizer": "existing YOLO hand detector; requires models/best_416.pt with matching SHA-256",
            "limitations": ["Offline isolated clips; live camera and mouse accuracy not measured",
                            "Weak click recognition; training/validation generalization gap",
                            "One seed and repeatedly used validation set; not evidence of statistical significance",
                            "The original official test set was previously evaluated for full-frame baselines",
                            "Sampled offline action windows differ from fixed-rate online windows"]}
    (output / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", newline="\n")
    print(json.dumps({"output": str(output), "selected_candidate": selected["name"],
                      "checkpoint_sha256": card["checkpoint_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("artifacts/ipn/geometry_trial"))
    parser.add_argument("--output", type=Path, default=Path("models/rgb_experimental"))
    args = parser.parse_args()
    export(args.geometry, args.output)
