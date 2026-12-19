"""Export the validation-selected landmark classifier, without enabling mouse control."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import json
from pathlib import Path
import shutil

import torch

from ipn_data import sha256
from landmark_features import fingerprint


def main():
    root = Path(__file__).resolve().parents[2]
    results = root / "artifacts/ipn/landmark_trial"
    comparison = json.loads((results / "runs/landmark_comparison.json").read_text())
    if comparison["test_opened_in_trial"]:
        raise ValueError("Expected validation-only selection")
    selected = comparison["selected_landmark_model"]
    variant = selected["name"].split()[-1]
    if variant not in ("mean", "temporal"):raise ValueError("Unknown selected architecture")
    checkpoint = results / f"runs/{variant}_seed42/best.pt"
    if sha256(checkpoint) != selected["checkpoint_sha256"]:raise ValueError("Selected model hash changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if fingerprint(config["landmark_estimator"]) != config["pipeline_sha256"]:
        raise ValueError("Feature contract mismatch")
    fit = json.loads((checkpoint.parent / "fit.json").read_text())
    if fit["checkpoint_sha256"] != selected["checkpoint_sha256"] or fit["test_opened"]:
        raise ValueError("Fit diagnostic mismatch")
    output = root / "models/landmark_experimental"
    if output.exists():raise FileExistsError("Do not overwrite a frozen model export")
    output.mkdir(parents=True)
    shutil.copyfile(checkpoint, output / "classifier.pt")
    shutil.copyfile(results / "data/landmarks/landmark_manifest.json", output / "landmark_manifest.json")
    card = {"status": "experimental_preview_only", "system_mouse_input_enabled": False,
            "selection_metric": "validation macro-F1", "selected_variant": variant,
            "selected_epoch": saved["epoch"], "checkpoint_sha256": sha256(output / "classifier.pt"),
            "configuration": config, "validation": selected, "fit_diagnostic": fit, "comparison": comparison,
            "landmark_estimator_pretrained": True, "gesture_classifier_random_initialization": True,
            "dataset": "IPN Hand original RGB, CC-BY-4.0; https://gibranbenitez.github.io/IPN_Hand/",
            "task_model_path": "models/hand_landmarker.task",
            "limitations": ["Offline isolated action labels do not specify mouse-down/up timestamps",
                            "Landmarks are model predictions, including inferred depth; not manual joint ground truth",
                            "Landmark failures and all clips are retained; validation has 725 clips",
                            "One seed, repeated development validation; live camera and event accuracy unmeasured",
                            "Original full-frame baselines previously used the official test set"]}
    (output / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", newline="\n")
    print(json.dumps({"export": str(output), "variant": variant, "sha256": card["checkpoint_sha256"]}))


if __name__ == "__main__":main()
