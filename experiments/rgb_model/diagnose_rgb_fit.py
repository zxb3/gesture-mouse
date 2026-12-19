"""Measure training/validation fit of a frozen checkpoint, without opening test."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from crop_rgb import cache_metadata
from ipn_data import sha256
from rgb_model import RGBGestureNet
from train_rgb import RGBClips, evaluate, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("Checkpoint manifest mismatch")
    if config.get("input_view", "full") == "hand_crop":
        cache_metadata(args.frames, config["manifest_sha256"], config["input_pipeline_sha256"])
    model = RGBGestureNet(variant=config["variant"], use_geometry=config.get("geometry", False)).to(args.device)
    model.load_state_dict(saved["model"])
    result = {"checkpoint_sha256": sha256(args.checkpoint), "selected_epoch": saved["epoch"],
              "geometry": config.get("geometry", False),
              "input_view": config.get("input_view", "full"), "test_opened": False, "scores": {}}
    for split in ("train", "val"):
        data = RGBClips(args.manifest, args.frames, split, config["imgsz"], augment=False,
                        single_frame=config["variant"] == "frame", with_geometry=config.get("geometry", False))
        score = evaluate(model, loader(data, args), args.device)
        result["scores"][split] = score
        print(json.dumps({"fit_split": split, "accuracy": score["accuracy"], "macro_f1": score["macro_f1"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
