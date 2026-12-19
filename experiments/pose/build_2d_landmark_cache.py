"""Build a matched MediaPipe XY-only baseline; never reinterpret depth as visibility."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ipn_data import sha256
from landmark_features import encode_hand, fingerprint, load_cache


def build(args):
    metadata, data, _ = load_cache(args.source, sha256(args.manifest))
    if args.output.exists():raise FileExistsError(args.output)
    features, points = data["features"], data["points"].copy()
    sizes, videos, frames = data["sizes"], data["videos"], data["frames"]
    points[..., 2] = 0  # Drop estimated depth entirely.
    output = np.zeros_like(features)
    started = time.monotonic()
    for index in range(len(points)):
        for hand in range(2):
            if features[index, hand, -1]:
                output[index, hand] = encode_hand(points[index, hand], *sizes[index])
        if index % 8192 == 0:print(json.dumps({"frames": index, "total": len(points)}), flush=True)
    pipeline = dict(metadata["pipeline"], coordinate_mode="2D XY; local z is explicitly zero; five 2D angle cosines",
                    parent_pipeline_sha256=metadata["pipeline_sha256"],
                    parent_data_sha256=metadata["data_sha256"],
                    extract_code_sha256=sha256(Path(__file__)))
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "landmarks.npz", features=output, points=points,
                        sizes=sizes, videos=videos, frames=frames)
    result = dict(metadata, pipeline=pipeline, pipeline_sha256=fingerprint(pipeline),
                  data_sha256=sha256(args.output / "landmarks.npz"),
                  hand_counts={str(i): int((output[..., -1].sum(1) == i).sum()) for i in (0, 1, 2)},
                  elapsed_seconds=time.monotonic() - started)
    (args.output / "landmark_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())
