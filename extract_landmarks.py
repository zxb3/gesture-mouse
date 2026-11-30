"""Extract frozen MediaPipe IMAGE-mode predictions, without action-label input."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import time

import cv2
import numpy as np

from ipn_data import sha256
from landmark_features import encode_hand, fingerprint, read_manifest

TASK_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
TASK = None


def initialize(weights, confidence):
    global TASK, MP
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    import mediapipe as mp
    MP = mp
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=weights),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=confidence, min_hand_presence_confidence=confidence)
    TASK = mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_one(item):
    video, index, path = item
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Missing source frame: {path}")
    height, width = image.shape[:2]
    result = TASK.detect(MP.Image(image_format=MP.ImageFormat.SRGB,
                                 data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    raw = np.zeros((2, 21, 3), dtype=np.float32)
    features = np.zeros((2, 72), dtype=np.float32)
    hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)
    for slot, hand in enumerate(hands[:2]):
        points = np.asarray([(p.x, p.y, p.z) for p in hand], dtype=np.float32)
        encoded = encode_hand(points, width, height)
        if encoded[-1] == 1:
            raw[slot], features[slot] = points, encoded
    return video, index, features, raw, (width, height)


def audit_rows(rows):
    selected = []
    for split in ("train", "val"):
        labels = sorted({row["label"] for row in rows if row["split"] == split})
        for label in labels:
            candidates = [row for row in rows if row["split"] == split and row["label"] == label]
            import hashlib
            chosen = min(candidates, key=lambda row: hashlib.sha256(
                f"42:{row['video']}:{row['start']}".encode()).hexdigest())
            selected.append(chosen)
    return selected


def build(args):
    if args.output.exists():
        raise FileExistsError("Choose a new immutable landmark cache")
    if sha256(args.weights) != TASK_SHA:
        raise ValueError("Unexpected landmark model weights")
    version = importlib.metadata.version("mediapipe")
    if version != "0.10.35":
        raise ValueError("This experiment pins mediapipe==0.10.35")
    rows = [row for row in read_manifest(args.manifest) if row["split"] in ("train", "val")]
    if args.audit:
        rows = audit_rows(rows)
    keys = set()
    for row in rows:
        indices = row["frame_indices"]
        keys.update((row["video"], index) for index in
                    ([indices[0], indices[len(indices) // 2], indices[-1]] if args.audit else indices))
    keys = sorted(keys)
    pipeline = {"manifest_sha256": sha256(args.manifest), "model_sha256": TASK_SHA,
                "mediapipe": version, "running_mode": "IMAGE; independent sampled frames; no tracking state",
                "num_hands": 2, "confidence": args.confidence, "feature_dimensions": 72,
                "feature_code_sha256": sha256(Path(__file__).with_name("landmark_features.py")),
                "extract_code_sha256": sha256(Path(__file__)),
                "coordinates": "image xyz scaled by width/height/width; wrist origin; palm scale; min scale 4px",
                "hand_selection": "all predicted hands, up to two; independent of action labels",
                "missing": "zero features and observed mask=0; keep all clips"}
    args.output.mkdir(parents=True)
    metadata = {"status": "building", "audit_only": args.audit, "pipeline": pipeline,
                "pipeline_sha256": fingerprint(pipeline), "frames_expected": len(keys),
                "splits": ["train", "val"], "test_opened": False}
    meta_path = args.output / "landmark_manifest.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    items = [(video, index, str(args.frames / video / f"{video}_{index:06d}.jpg")) for video, index in keys]
    features, raw, sizes, counts = [], [], [], Counter()
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(str(args.weights.resolve()), args.confidence)) as pool:
        for offset, (video, index, encoded, points, size) in enumerate(pool.map(extract_one, items, chunksize=16), 1):
            assert (video, index) == keys[offset - 1]
            features.append(encoded);raw.append(points);sizes.append(size)
            counts[str(int(encoded[:, -1].sum()))] += 1
            if offset % 256 == 0 or offset == len(keys):
                print(json.dumps({"frames": offset, "total": len(keys), "hand_counts": counts,
                                  "elapsed_seconds": time.monotonic() - started}), flush=True)
    temporary = args.output / "landmarks.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, videos=np.asarray([k[0] for k in keys]),
                            frames=np.asarray([k[1] for k in keys]), features=np.stack(features),
                            points=np.stack(raw), sizes=np.asarray(sizes))
    temporary.replace(args.output / "landmarks.npz")
    metadata.update(status="complete", frames=len(keys), hand_counts=counts,
                    data_sha256=sha256(args.output / "landmarks.npz"),
                    elapsed_seconds=time.monotonic() - started)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=.5)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.confidence <= 1:
        parser.error("Require positive workers and confidence in (0,1]")
    build(args)
