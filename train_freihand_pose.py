"""A fixed 15-epoch stage: independent FreiHAND supervision or matched IPN adaptation."""
import argparse
import csv
import json
from pathlib import Path

from fetch_freihand import atomic_json
from ipn_data import sha256


def metric_row(metric):
    return {"pose_map50": float(metric.pose.map50), "pose_map50_95": float(metric.pose.map),
            "box_map50": float(metric.box.map50), "box_map50_95": float(metric.box.map)}


def train(args):
    from ultralytics import YOLO
    run = args.output
    report_path = run.parent / (run.name + "_result.json")
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if sha256(run / "weights/best.pt") != report["checkpoint_sha256"]:raise ValueError("Completed pose weights changed")
        print(json.dumps(report));return
    initial = sha256(args.weights)
    contract = {"stage": args.stage, "initial_pose_sha256": initial, "data_yaml_sha256": sha256(args.data),
                "epochs": 15, "lr": .0002, "batch": 32, "imgsz": 640, "seed": 42}
    contract_path = run.parent / (run.name + "_contract.json")
    run.parent.mkdir(parents=True, exist_ok=True)
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:raise ValueError("Stage contract changed during resume")
    else:atomic_json(contract_path, contract)
    before_path = run.parent / (run.name + "_before.json")
    if args.stage == "freihand" and not before_path.exists():
        before = YOLO(str(args.weights), task="pose").val(data=str(args.data.resolve()), imgsz=640, batch=32,
                    workers=4, device=0, plots=False, project=str(run.parent.resolve()), name=run.name + "_baseline")
        atomic_json(before_path, dict(metric_row(before), checkpoint_sha256=initial))
    if run.exists():
        if not (run / "weights/last.pt").exists():raise ValueError("Incomplete run has no resumable checkpoint")
        model = YOLO(str(run / "weights/last.pt"), task="pose")
        model.train(resume=True)
    else:
        model = YOLO(str(args.weights), task="pose")
        if list(model.model.kpt_shape) != [21, 3]:raise ValueError("Require trained 21-point hand initialization")
        model.train(data=str(args.data.resolve()), epochs=15, imgsz=640, batch=32, workers=4, device=0,
                    seed=42, deterministic=True, optimizer="AdamW", lr0=.0002, lrf=.1, cos_lr=True,
                    weight_decay=.0005, patience=0, amp=False, warmup_epochs=1, degrees=10,
                    translate=.05, scale=.2, fliplr=.5, mosaic=0,
                    project=str(run.parent.resolve()), name=run.name, exist_ok=False, plots=False)
    history = list(csv.DictReader((run / "results.csv").open()))
    if len(history) != 15:raise ValueError("Pose stage did not complete all 15 epochs")
    best = run / "weights/best.pt"
    metrics = YOLO(str(best), task="pose").val(data=str(args.data.resolve()), imgsz=640,
                                                batch=32, workers=4, device=0, plots=False)
    result = dict(contract, **metric_row(metrics), checkpoint_sha256=sha256(best),
                  stage=("FreiHAND independent pose supervision" if args.stage == "freihand" else
                         "FreiHAND 15 epochs followed by matched IPN TRAIN-only 15-epoch adaptation"),
                  validation_scope=("1024 official FreiHAND evaluation samples used for pose selection" if args.stage == "freihand"
                                    else "same six internal IPN TRAIN groups and pseudo labels as prior domain baseline"),
                  ipn_outer_validation_used_for_pose_training_or_selection=False, ipn_test_opened=False,
                  new_model_ready_for_mouse=False)
    if before_path.exists():result["before"] = json.loads(before_path.read_text())
    atomic_json(report_path, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True);parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True);parser.add_argument("--stage", choices=("freihand", "domain"), required=True)
    train(parser.parse_args())
