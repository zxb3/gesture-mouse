"""Offline MediaPipe VIDEO annotation and review proposals for complete mouse sessions."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from ipn_data import sha256
from landmark_features import fingerprint
from mouse_pseudo import ClickRules, ClickTeacher, RULE_VERSION, hand_angles


def read_session(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "session.json").read_text())
    if metadata["schema"] != "mouse-session-v1" or metadata["status"] != "complete":
        raise ValueError("Require a complete recorded/imported session")
    if metadata["split"] not in ("train", "val", "test"):
        raise ValueError("Invalid session split")
    video = (folder / metadata["video"]).resolve()
    if not video.is_relative_to(folder.resolve()) or sha256(video) != metadata["video_sha256"]:
        raise ValueError("Video path/checksum mismatch")
    if sha256(folder / "timestamps.jsonl") != metadata["timestamps_sha256"]:
        raise ValueError("Frame timestamp checksum mismatch")
    rows = [json.loads(line) for line in (folder / "timestamps.jsonl").read_text().splitlines()]
    times = np.asarray([row["seconds"] for row in rows], np.float64)
    if len(rows) != metadata["frames"] or len(rows) < 2 or not np.isfinite(times).all() or times[0] < 0:
        raise ValueError("Invalid frame count or timestamps")
    if np.any(np.diff(times) <= 0) or [row["frame"] for row in rows] != list(range(len(rows))):
        raise ValueError("Frame times/indices must increase strictly")
    return metadata, rows, video


def import_video(args):
    if args.output.exists():
        raise FileExistsError("Choose a new session directory")
    if args.output.resolve().is_relative_to(args.video.resolve()):
        raise ValueError("Invalid output path")
    capture = cv2.VideoCapture(str(args.video))
    count = 0
    try:
        if not capture.isOpened():raise OSError("Could not open video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:raise ValueError("Imported video requires a valid encoded FPS")
        while True:
            ok, frame = capture.read()
            if not ok:break
            height, width = frame.shape[:2];count += 1
    finally:
        capture.release()
    if count < 2:raise ValueError("Video must contain at least two decodable frames")
    args.output.mkdir(parents=True)
    target = args.output / ("video" + args.video.suffix.lower())
    shutil.copy2(args.video, target)
    (args.output / "timestamps.jsonl").write_text("".join(json.dumps({"frame": i, "seconds": i / fps,
                                                                  "prompt": "unlabeled"}) + "\n" for i in range(count)))
    metadata = {"schema": "mouse-session-v1", "status": "complete", "person": args.person,
                "session": args.output.name, "split": args.split, "video": target.name,
                "frames": count, "width": width, "height": height, "nominal_fps": fps,
                "timing_source": "encoded FPS; no original camera timestamps available",
                "prompt_is_ground_truth": False, "system_input_sent": False,
                "video_sha256": sha256(target), "timestamps_sha256": sha256(args.output / "timestamps.jsonl")}
    (args.output / "session.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"imported": str(args.output), "frames": count}))


def proposals(times, frames, events, video_sha):
    output = []
    last = float(times[-1])
    for event in events:
        end = min(last, event["end_seconds"] + .15)
        start = max(float(times[0]), end - 1.5)
        label = event["suggested_label"]
        if event["start_seconds"] < start:
            label = "unlabeled"
        output.append({"start_seconds": start, "end_seconds": end, "suggested_label": label,
                       "reason": event["reason"], "event": event})
    for end in np.arange(times[0] + 1.5, last + 1e-8, 1.6):
        start = float(end - 1.5)
        if any(start <= row["end_seconds"] and end >= row["start_seconds"] for row in output):
            continue
        indices = np.flatnonzero((times >= start) & (times <= end))
        neutral = len(indices) > 1 and all(frames[i]["phase"] == "neutral" for i in indices)
        output.append({"start_seconds": start, "end_seconds": float(end),
                       "suggested_label": "neutral" if neutral else "unlabeled",
                       "reason": "stable_neutral" if neutral else "unresolved_window"})
    for row in output:
        row["candidate_id"] = fingerprint({"video_sha256": video_sha, "rule_version": RULE_VERSION, **row})[:20]
        row["review_status"] = "pending"
    return sorted(output, key=lambda row: (row["start_seconds"], row["candidate_id"]))


def annotate(args):
    metadata, timing, video = read_session(args.session)
    target = args.session / "annotation.json"
    if target.exists():raise FileExistsError("Existing annotation is immutable; use a new session for a changed rule run")
    import mediapipe as mp
    if importlib.metadata.version("mediapipe") != "0.10.35":
        raise ValueError("This annotation protocol is pinned to MediaPipe 0.10.35")
    source = json.loads(args.task.with_suffix(".source.json").read_text())
    if sha256(args.task) != source["sha256"]:
        raise ValueError("Teacher model checksum mismatch")
    rules = ClickRules(bend=args.bend, release=args.release)
    teacher = ClickTeacher(rules)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5)
    task = mp.tasks.vision.HandLandmarker.create_from_options(options)
    capture = cv2.VideoCapture(str(video))
    points, records, events = [], [], []
    previous_ms = -1
    try:
        for row in timing:
            ok, image = capture.read()
            if not ok:raise OSError("Video ended before its timestamp sidecar")
            height, width = image.shape[:2]
            milliseconds = max(previous_ms + 1, round(row["seconds"] * 1000))
            previous_ms = milliseconds
            result = task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), milliseconds)
            hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)
            value = np.zeros((2, 21, 3), np.float32)
            for slot, hand in enumerate(hands[:2]):
                value[slot] = [(p.x, p.y, p.z) for p in hand]
            pose = hand_angles(value[0], width, height) if len(hands) == 1 else None
            phase, event = teacher.update(row["seconds"], pose)
            if event:events.append(event)
            points.append(value)
            records.append({"frame": row["frame"], "seconds": row["seconds"], "phase": phase,
                            "hands": len(hands), "valid_single_hand": pose is not None,
                            "index_angle": pose["index"] if pose else None,
                            "middle_angle": pose["middle"] if pose else None})
        if capture.read()[0]:raise ValueError("Video contains extra frames without timestamps")
        event = teacher.finish()
        if event:events.append(event)
    finally:
        capture.release();task.close()
    np.savez_compressed(args.session / "teacher_points.npz", points=np.asarray(points),
                        timestamps=np.asarray([row["seconds"] for row in timing], np.float64))
    (args.session / "teacher_frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    candidates = proposals(np.asarray([row["seconds"] for row in timing]), records, events, metadata["video_sha256"])
    (args.session / "candidates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in candidates))
    pipeline = {"rule_version": RULE_VERSION, "rules": asdict(rules), "mediapipe": "0.10.35",
                "opencv": cv2.__version__, "numpy": np.__version__,
                "model_sha256": sha256(args.task), "running_mode": "VIDEO; reset per session",
                "code_sha256": sha256(Path(__file__)), "rule_code_sha256": sha256(Path(__file__).with_name("mouse_pseudo.py")),
                "quality": "single hand; finite geometry; in-bounds joints; palm size; wrist jumps; not per-joint confidence"}
    document = {"schema": "mouse-annotation-v1", "status": "complete", "session_sha256": sha256(args.session / "session.json"),
                "pipeline": pipeline, "pipeline_sha256": fingerprint(pipeline),
                "points_sha256": sha256(args.session / "teacher_points.npz"),
                "frames_sha256": sha256(args.session / "teacher_frames.jsonl"),
                "candidates_sha256": sha256(args.session / "candidates.jsonl"),
                "frames": len(records), "candidates": len(candidates), "events": len(events),
                "automatic_labels_are_ground_truth": False, "manual_review_required": True, "system_input_sent": False}
    target.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import-video")
    importer.add_argument("--video", type=Path, required=True);importer.add_argument("--output", type=Path, required=True)
    importer.add_argument("--person", required=True);importer.add_argument("--split", choices=("train", "val", "test"), default="train")
    labeler = commands.add_parser("annotate")
    labeler.add_argument("--session", type=Path, required=True)
    labeler.add_argument("--task", type=Path, default=Path("models/hand_landmarker.task"))
    labeler.add_argument("--bend", type=float, default=110);labeler.add_argument("--release", type=float, default=150)
    args = parser.parse_args()
    (import_video if args.command == "import-video" else annotate)(args)
