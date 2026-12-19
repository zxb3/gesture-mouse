"""Diagnostic pose evaluation of the prior deployed baseline on the same FH validation subset."""
import argparse
from pathlib import Path

from fetch_freihand import atomic_json
from ipn_data import sha256


def evaluate(args):
    from ultralytics import YOLO
    from train_freihand_pose import metric_row
    if sha256(args.weights) != "cf5880a06974bf7269a8955f72c613cd156b7226af5e70edcdc19b4204264825":
        raise ValueError("Expected the unchanged prior IPN-domain pose baseline")
    metrics = YOLO(str(args.weights), task="pose").val(data=str(args.data.resolve()), imgsz=640,
                      batch=32, workers=4, device=0, plots=False)
    result = dict(metric_row(metrics), model_sha256=sha256(args.weights), data_yaml_sha256=sha256(args.data),
                  validation_scope="same 1024 official FreiHAND pose-validation samples; no training or model selection",
                  primary_action_results_changed=False, source_sha256=sha256(Path(__file__)))
    atomic_json(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True);parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/freihand_prior_domain.json"))
    evaluate(parser.parse_args())
