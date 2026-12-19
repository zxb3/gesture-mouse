"""Fine-tune COCO-initialized YOLO11n-Pose on audited hand pseudo labels."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def main(args):
    import torch
    import ultralytics
    from ultralytics import YOLO
    run = Path("runs/pose_hand_seed42")
    if args.resume:
        model = YOLO(str(run / "weights/last.pt"), task="pose")
        model.train(resume=True)
    else:
        if run.exists():raise FileExistsError("Do not overwrite an existing pose experiment")
        model = YOLO(str(args.weights), task="pose")
        model.train(data=str(args.data.resolve()), epochs=50, imgsz=640, batch=32, workers=4,
                    device=0, seed=42, deterministic=True, optimizer="AdamW", lr0=.001,
                    lrf=.01, cos_lr=True, weight_decay=.0005, patience=0, amp=False,
                    degrees=15, translate=.1, scale=.4, fliplr=.5, mosaic=.5, close_mosaic=10,
                    project=str(run.parent.resolve()), name="pose_hand_seed42", exist_ok=False, plots=False)
    best = run / "weights/best.pt"
    final = YOLO(str(best), task="pose")
    if list(final.model.kpt_shape) != [21, 3]:raise ValueError("Expected hand keypoints")
    metric = final.val(data=str(args.data.resolve()), imgsz=640, batch=32, workers=4, device=0, plots=False)
    report = {"task": "hand 2D keypoint estimation", "epochs": 50, "initial_weights_sha256": sha256(args.weights),
              "checkpoint_sha256": sha256(best), "ultralytics": ultralytics.__version__, "torch": str(torch.__version__),
              "kpt_shape": [21, 3], "third_channel": "visibility/confidence, not depth",
              "selection": "Ultralytics validation fitness = box fitness + pose fitness",
              "pose_map50": float(metric.pose.map50), "pose_map50_95": float(metric.pose.map),
              "box_map50": float(metric.box.map50), "box_map50_95": float(metric.box.map),
              "label_quality": "agreement against public MediaPipe-generated pseudo labels; not manual joint ground truth",
              "mouse_accuracy": "not_measured", "new_model_ready_for_mouse": False}
    Path("runs/pose_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True);parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
