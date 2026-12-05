"""Audit detection coverage and fixed examples; predictions are not ground truth."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from extract_landmarks import audit_rows
from ipn_data import sha256
from landmark_features import load_cache, read_manifest

EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def audit(args):
    metadata, data, lookup = load_cache(args.cache, sha256(args.manifest), allow_audit=True)
    features, points = data["features"], data["points"]
    rows = [row for row in read_manifest(args.manifest) if row["split"] in ("train", "val")]
    counts = {}
    for label in sorted({row["label"] for row in rows}):
        keys = {(row["video"], index) for row in rows if row["label"] == label for index in row["frame_indices"]}
        counter = Counter(str(int(features[lookup[key], :, -1].sum())) for key in keys if key in lookup)
        counts[label] = dict(counter)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"purpose": "landmark prediction coverage and visual audit, not ground-truth keypoint accuracy",
              "test_opened": False, "pipeline_sha256": metadata["pipeline_sha256"],
              "frames": metadata["frames"], "per_class_hand_counts": counts, "examples": []}
    chosen = audit_rows(rows)
    for split in ("train", "val"):
        selected = [row for row in chosen if row["split"] == split]
        cells = []
        click_cells = []
        for row in selected:
            indices = row["frame_indices"]
            frames = [indices[0], indices[len(indices) // 2], indices[-1]]
            images = []
            for index in frames:
                key = row["video"], index
                position = lookup[key]
                image = cv2.imread(str(args.frames / key[0] / f"{key[0]}_{index:06d}.jpg"))
                if image is None:
                    raise ValueError("Missing audit image")
                h, w = image.shape[:2]
                for hand, valid in zip(points[position], features[position, :, -1]):
                    if not valid:
                        continue
                    xy = [(round(p[0] * w), round(p[1] * h)) for p in hand]
                    for a, b in EDGES:
                        cv2.line(image, xy[a], xy[b], (40, 220, 40), 1, cv2.LINE_AA)
                    for point in xy:
                        cv2.circle(image, point, 2, (0, 30, 255), -1)
                image = cv2.resize(image, (320, 240))
                cv2.rectangle(image, (0, 0), (320, 24), (20, 20, 20), -1)
                cv2.putText(image, f"{row['label']}  frame {index}  hands {int(features[position,:,-1].sum())}",
                            (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
                images.append(image)
            strip = np.concatenate(images, axis=1)
            cells.append(strip)
            if row["label"] in ("B0A", "B0B", "G01", "G02", "G08", "G09"):
                click_cells.append(strip)
            report["examples"].append({"split": split, "label": row["label"], "video": row["video"], "frames": frames})
        cv2.imwrite(str(args.output / f"{split}_all.png"), np.concatenate(cells))
        cv2.imwrite(str(args.output / f"{split}_clicks.png"), np.concatenate(click_cells))
    (args.output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"frames": report["frames"], "per_class_hand_counts": counts}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
