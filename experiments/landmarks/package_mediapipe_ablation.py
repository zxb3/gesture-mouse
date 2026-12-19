"""Export the full-input seed-42 classifier from the verified MediaPipe trial."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import json
from pathlib import Path
import shutil

import torch

from collect_mediapipe_ablation import ARTIFACTS
from ipn_data import sha256
from landmark_features import fingerprint


def package():
    report = json.loads((ARTIFACTS / "runs/comparison.json").read_text())
    if report["test_opened"] or report["release_checkpoint"] != "full_42":
        raise ValueError("Unexpected release protocol")
    result = next(row for row in report["variants"]["full"]["by_seed"] if row["seed"] == 42)
    source = ARTIFACTS / "runs/full_42/best.pt"
    if sha256(source) != result["checkpoint_sha256"]:
        raise ValueError("Release checkpoint checksum mismatch")
    checkpoint = torch.load(source, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    pipeline = config["landmark_estimator"]
    task = Path("models/hand_landmarker.task")
    if (config.get("input_ablation") is not None or config["seed"] != 42
            or fingerprint(pipeline) != config["pipeline_sha256"] or sha256(task) != pipeline["model_sha256"]):
        raise ValueError("Checkpoint or landmark input contract mismatch")
    output = Path("models/landmark_mediapipe")
    output.mkdir()
    shutil.copyfile(source, output / "classifier.pt")
    card = {"status": "recognition_preview", "system_mouse_input_enabled": False,
            "mediapipe_required": True, "model_training": {"landmark_estimator": "frozen pretrained MediaPipe",
                "gesture_classifier": "project TCN, trained from random initialization"},
            "task_model_path": task.as_posix(), "configuration": config,
            "checkpoint_sha256": result["checkpoint_sha256"], "validation": result,
            "comparison_path": (ARTIFACTS / "runs/comparison.json").as_posix(),
            "selection": "Epoch selected by macro-F1; release seed fixed at 42 before fitting",
            "live_camera_accuracy": "not_measured", "test_opened": False}
    (output / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", newline="\n")
    print(json.dumps({"output": output.as_posix(), "checkpoint_sha256": result["checkpoint_sha256"]}))


if __name__ == "__main__":
    package()
