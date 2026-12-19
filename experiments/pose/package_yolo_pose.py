"""Export a completed YOLO-Pose/TCN experiment with its exact input contract."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import shutil

import torch

from ipn_data import sha256
from landmark_features import fingerprint


def main(args):
    root = Path(__file__).resolve().parents[2]
    results = args.results.resolve()
    comparison = json.loads((results / "runs" / args.comparison).read_text())
    if comparison["test_opened"]:raise ValueError("Expected validation-only action experiment")
    pose = results / "runs" / args.pose_run / "weights/best.pt"
    checkpoint = results / "runs/yolo_2d_tcn/best.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"];pipeline = config["landmark_estimator"]
    if sha256(pose) != comparison["pose_result"]["checkpoint_sha256"] or sha256(pose) != pipeline["model_sha256"]:
        raise ValueError("Pose weights and action feature contract differ")
    if sha256(checkpoint) != comparison["evidence"][2]["checkpoint_sha256"]:
        raise ValueError("Action checkpoint changed")
    if fingerprint(pipeline) != config["pipeline_sha256"]:raise ValueError("Invalid feature contract")
    output = args.output.resolve()
    if output.exists():raise FileExistsError("Do not overwrite a frozen export")
    output.mkdir(parents=True)
    shutil.copyfile(pose, output / "pose.pt");shutil.copyfile(checkpoint, output / "classifier.pt")
    card = {"status": "experimental_preview_only", "deployment_requires_mediapipe": False,
            "system_mouse_input_enabled": False, "pose_sha256": sha256(output / "pose.pt"),
            "classifier_sha256": sha256(output / "classifier.pt"), "configuration": config,
            "validation": comparison["evidence"][2], "comparison": comparison,
            "fit_diagnostic": json.loads((checkpoint.parent / "fit.json").read_text()),
            "pose_training": comparison["pose_result"].get("stage", "COCO-initialized YOLO11n-Pose fine-tuned on public hand pseudo labels"),
            "pose_dataset": "Ultralytics Hand Keypoints, CC-BY-NC-SA-4.0; https://docs.ultralytics.com/datasets/pose/hand-keypoints/",
            "action_dataset": "IPN Hand original RGB, CC-BY-4.0; https://gibranbenitez.github.io/IPN_Hand/",
            "limitations": ["Pseudo-label pose mAP is not manually verified joint accuracy",
                            "XY-only model; YOLO visibility/confidence is never treated as depth",
                            "Offline clip classification; live click precision, latency and mouse events unmeasured",
                            "IPN demonstration gestures may differ from personal finger-bending habits",
                            "One seed and development validation; no new IPN test evaluation"]}
    domain_audit = results / "data/domain/domain_audit.json"
    if domain_audit.exists():
        domain = json.loads(domain_audit.read_text())
        card["domain_adaptation"] = {key: domain[key] for key in
            ("pose_train_groups", "pose_val_groups", "outer_action_val_groups", "ipn_pose_counts",
             "public_replay_images", "outer_action_validation_used_for_pose_training_or_selection")}
        card["pose_dataset"] += "; domain adaptation uses IPN original TRAIN-only frozen pseudo labels and public replay"
    freihand_audit = results / "data/freihand_pose/dataset_audit.json"
    if freihand_audit.exists():
        independent = json.loads(freihand_audit.read_text())
        card["freihand_supervision"] = {key: independent[key] for key in
            ("freihand_counts", "public_train_replay", "sampling", "validation_scope",
             "person_disjoint_claimed", "all_background_versions_grouped", "samples_sha256")}
        card["pose_dataset"] += "; FreiHAND official multiview annotations, research/noncommercial terms; https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html"
        card["limitations"].append("Bounded FreiHAND pilot: one version per selected base sample; official evaluation subset used for pose validation")
    (output / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", newline="\n")
    print(json.dumps({"export": str(output), "pose_sha256": card["pose_sha256"], "classifier_sha256": card["classifier_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/ipn/yolo_pose_trial"))
    parser.add_argument("--comparison", default="yolo_pose_comparison.json")
    parser.add_argument("--pose-run", default="pose_hand_seed42")
    parser.add_argument("--output", type=Path, default=Path("models/yolo_pose_experimental"))
    main(parser.parse_args())
