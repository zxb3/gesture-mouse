"""Small-learning-rate pose adaptation; original action validation is untouched."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def main(args):
    from ultralytics import YOLO
    output = Path("runs/pose_domain")
    if output.exists():raise FileExistsError("Use a new domain adaptation run")
    model = YOLO(str(args.weights), task="pose")
    model.train(data=str(args.data.resolve()), epochs=15, imgsz=640, batch=32, workers=4, device=0,
                seed=42, deterministic=True, optimizer="AdamW", lr0=.0002, lrf=.1, cos_lr=True,
                weight_decay=.0005, patience=0, amp=False, warmup_epochs=1,
                degrees=10, translate=.05, scale=.2, fliplr=.5, mosaic=0,
                project=str(output.parent.resolve()), name=output.name, exist_ok=False, plots=False)
    best = output / "weights/best.pt"
    metric = YOLO(str(best), task="pose").val(data=str(args.data.resolve()), imgsz=640,
                                               batch=32, workers=4, device=0, plots=False)
    result = {"stage": "IPN training-domain pose adaptation", "epochs": 15,
              "initial_pose_sha256": sha256(args.weights), "checkpoint_sha256": sha256(best),
              "pose_map50": float(metric.pose.map50), "pose_map50_95": float(metric.pose.map),
              "validation_scope": "inner split from original IPN TRAIN people; pseudo-label agreement",
              "outer_action_validation_used_for_pose_training_or_selection": False,
              "test_opened": False, "new_model_ready_for_mouse": False}
    Path("runs/pose_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True);parser.add_argument("--weights", type=Path, required=True)
    main(parser.parse_args())
