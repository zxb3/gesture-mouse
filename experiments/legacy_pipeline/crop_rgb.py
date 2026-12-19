"""Build a causal, label-independent hand crop cache for the RGB experiment."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from ipn_data import sha256, participant_group


class CropTracker:
    def __init__(self, scale=1.5, hold_frames=0):
        if scale < 1 or hold_frames < 0:
            raise ValueError("Invalid crop margin or hold duration")
        self.scale, self.hold_frames = scale, hold_frames
        self.last_box, self.last_seen = None, None

    def update(self, boxes, width, height, frame):
        valid = []
        for values in boxes:
            x1, y1, x2, y2 = map(float, values[:4])
            if not all(math.isfinite(x) for x in (x1, y1, x2, y2)):
                continue
            x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                valid.append((x1, y1, x2, y2))
        if valid:
            # Preserve both hands when the action requires two hands.
            box = (min(b[0] for b in valid), min(b[1] for b in valid),
                   max(b[2] for b in valid), max(b[3] for b in valid))
            self.last_box, self.last_seen = box, frame
            mode = "detected"
        elif self.last_box is not None and 0 <= frame - self.last_seen <= self.hold_frames:
            box, mode = self.last_box, "held"
        else:
            return None, "full_frame"
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        side = max(8, math.ceil(max(box[2] - box[0], box[3] - box[1]) * self.scale))
        left, top = math.floor(cx - side / 2), math.floor(cy - side / 2)
        return (left, top, left + side, top + side), mode


def crop_image(image, box):
    if box is None:
        return image.copy()
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    if x1 >= x2 or y1 >= y2 or x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        raise ValueError("Crop does not intersect image")
    roi = image[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    return cv2.copyMakeBorder(roi, max(0, -y1), max(0, y2 - height),
                              max(0, -x1), max(0, x2 - width), cv2.BORDER_CONSTANT,
                              value=(127, 127, 127))


def cache_metadata(frames, manifest_hash, expected_pipeline=None):
    path = Path(frames) / "crop_manifest.json"
    if not path.is_file():
        raise ValueError("Hand crop input requires a completed crop_manifest.json")
    metadata = json.loads(path.read_text())
    if (metadata.get("status") != "complete" or metadata.get("audit_limit") is not None or
            metadata["pipeline"]["manifest_sha256"] != manifest_hash):
        raise ValueError("Incomplete crop cache or mismatched clip manifest")
    import hashlib
    fingerprint = hashlib.sha256(json.dumps(metadata["pipeline"], sort_keys=True).encode()).hexdigest()
    if fingerprint != metadata["pipeline_sha256"] or (expected_pipeline and fingerprint != expected_pipeline):
        raise ValueError("Crop preprocessing differs from the trained checkpoint")
    return metadata


def build(args):
    import hashlib
    from ultralytics import YOLO
    if args.output.exists():
        raise FileExistsError("Choose a new output; crop cache is immutable")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    selected = [row for row in rows if row["split"] in args.splits]
    if not selected:
        raise ValueError("No clips selected")
    items, groups = {}, {}
    for row in rows:
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("Participant split overlap")
    for row in selected:
        participant_group(row["video"])
        for frame in row["frame_indices"]:
            items[(row["video"], frame)] = row["split"]
    ordered = sorted(items)
    if args.limit:
        ordered = ordered[:args.limit]
    pipeline = {"manifest_sha256": sha256(args.manifest), "detector_sha256": sha256(args.weights),
                "crop_code_sha256": sha256(Path(__file__)), "conf": args.conf,
                "detector_imgsz": 416, "scale": args.scale, "hold_frames": args.hold_frames,
                "hand_selection": "union of all detected hands; no labels used",
                "time_direction": "past and current sampled frames only; reset each video",
                "output": "native square crop with grey padding; JPEG quality 95; full-frame fallback"}
    fingerprint = hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True)
    meta = {"status": "building", "pipeline": pipeline, "pipeline_sha256": fingerprint,
            "splits": args.splits, "frames_expected": len(ordered), "audit_limit": args.limit}
    meta_path = args.output / "crop_manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    model = YOLO(str(args.weights), task="detect")
    counts, split_counts = Counter(), {}
    previous, tracker = None, None
    started = time.monotonic()
    with (args.output / "crop_records.jsonl").open("w") as log:
        for offset in range(0, len(ordered), args.batch):
            batch = ordered[offset:offset + args.batch]
            images = []
            for video, index in batch:
                image = cv2.imread(str(args.frames / video / f"{video}_{index:06d}.jpg"))
                if image is None:
                    raise ValueError(f"Missing or undecodable source frame: {video}/{index}")
                images.append(image)
            results = model.predict(images, imgsz=416, conf=args.conf, device=args.device,
                                    batch=args.batch, agnostic_nms=True, verbose=False)
            for (video, index), image, result in zip(batch, images, results):
                if video != previous:
                    tracker, previous = CropTracker(args.scale, args.hold_frames), video
                height, width = image.shape[:2]
                boxes = result.boxes.xyxy.cpu().tolist()
                box, mode = tracker.update(boxes, width, height, index)
                output = args.output / video / f"{video}_{index:06d}.jpg"
                output.parent.mkdir(exist_ok=True)
                if not cv2.imwrite(str(output), crop_image(image, box), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not save {output}")
                split = items[(video, index)]
                counts[mode] += 1
                split_counts.setdefault(split, Counter())[mode] += 1
                log.write(json.dumps({"video": video, "frame": index, "split": split,
                                      "mode": mode, "detections": len(boxes), "crop_box": box,
                                      "source_size": [width, height]}) + "\n")
            if offset % (args.batch * 20) == 0:
                print(json.dumps({"frames": offset + len(batch), "total": len(ordered),
                                  "counts": counts, "elapsed_seconds": time.monotonic() - started}), flush=True)
    meta.update(status="complete", frames_written=sum(counts.values()), counts=counts,
                per_split=split_counts, elapsed_seconds=time.monotonic() - started)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--hold-frames", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Audit only; never use a limited cache for formal training")
    args = parser.parse_args()
    if args.batch < 1 or not 0 < args.conf <= 1 or args.scale < 1 or args.hold_frames < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid crop settings")
    build(args)
