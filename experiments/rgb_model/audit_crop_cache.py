"""Report crop coverage by action and draw fixed train/validation examples."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.cache / "crop_manifest.json").read_text())
    if meta["status"] != "complete" or set(meta["splits"]) - {"train", "val"}:
        raise ValueError("Audit expects completed train/validation crops only")
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines()]
    label_for = {}
    for row in rows:
        if row["split"] in meta["splits"]:
            for index in row["frame_indices"]:
                label_for[(row["video"], index)] = row["label"]
    records = [json.loads(s) for s in (args.cache / "crop_records.jsonl").read_text().splitlines()]
    by_key, counts = {}, defaultdict(Counter)
    for row in records:
        key = row["video"], row["frame"]
        by_key[key] = row
        counts[label_for[key]][row["mode"]] += 1
    args.output.mkdir(parents=True, exist_ok=True)
    selected_ids = []
    for split in ("train", "val"):
        eligible = [r for r in rows if r["split"] == split]
        labels = sorted({r["label"] for r in eligible})
        canvas = np.full((len(labels) * 150, 6 * 180, 3), 235, dtype=np.uint8)
        for line, label in enumerate(labels):
            candidates = [r for r in eligible if r["label"] == label]
            row = min(candidates, key=lambda r: hashlib.sha256(f"42:{r['video']}:{r['start']}".encode()).hexdigest())
            selected_ids.append({"split": split, "label": label, "video": row["video"], "start": row["start"]})
            for col, index in enumerate([row["frame_indices"][i] for i in (0, 8, 15)]):
                info = by_key[(row["video"], index)]
                name = f"{row['video']}_{index:06d}.jpg"
                for view, base in enumerate((args.frames, args.cache)):
                    image = cv2.imread(str(base / row["video"] / name))
                    if image is None:
                        raise ValueError(name)
                    h, w = image.shape[:2]
                    ratio = min(175 / w, 120 / h)
                    image = cv2.resize(image, (round(w * ratio), round(h * ratio)))
                    x, y = (col * 2 + view) * 180, line * 150
                    canvas[y + 22:y + 22 + image.shape[0], x:x + image.shape[1]] = image
                    text = f"{label} {'raw' if view == 0 else info['mode']} {index}"
                    cv2.putText(canvas, text, (x + 2, y + 15), cv2.FONT_HERSHEY_SIMPLEX, .34, (30, 30, 30), 1)
        cv2.imwrite(str(args.output / f"{split}_examples.png"), canvas)
    report = {"purpose": "detector coverage audit, not ground-truth detection accuracy",
              "test_opened": False, "pipeline_sha256": meta["pipeline_sha256"],
              "frames": len(records), "per_action_modes": dict(counts),
              "example_rule": "minimum SHA-256 of seed 42 + video + segment start for each split/class",
              "examples": selected_ids}
    (args.output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"frames": len(records), "click_coverage": {k:counts[k] for k in ("G01", "G02")}}))


if __name__ == "__main__":
    main()
