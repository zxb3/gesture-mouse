"""Replay proposed mouse clips and append explicit human review decisions."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from annotate_mouse import read_session
from ipn_data import sha256
from landmark_features import fingerprint
from mouse_pseudo import LABELS


def load_annotation(folder):
    metadata, timing, video = read_session(folder)
    document = json.loads((folder / "annotation.json").read_text())
    if document["status"] != "complete" or document["session_sha256"] != sha256(folder / "session.json"):
        raise ValueError("Incomplete or stale session annotation")
    for filename, key in (("teacher_points.npz", "points_sha256"), ("teacher_frames.jsonl", "frames_sha256"),
                          ("candidates.jsonl", "candidates_sha256")):
        if sha256(folder / filename) != document[key]:raise ValueError("Annotation checksum mismatch: " + filename)
    if fingerprint(document["pipeline"]) != document["pipeline_sha256"]:
        raise ValueError("Annotation pipeline fingerprint mismatch")
    candidates = [json.loads(line) for line in (folder / "candidates.jsonl").read_text().splitlines()]
    if len(candidates) != document["candidates"] or len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate count/identity mismatch")
    return metadata, timing, video, document, candidates


def decisions(folder, candidates):
    path = folder / "reviews.jsonl"
    latest = {}
    known = {row["candidate_id"]: row for row in candidates}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            candidate = known.get(row["candidate_id"])
            if candidate is None or row["candidate_sha256"] != fingerprint(candidate):
                raise ValueError("Review refers to an unknown or changed candidate")
            if row["annotation_sha256"] != sha256(folder / "annotation.json"):
                raise ValueError("Review refers to a changed annotation")
            if row.get("human_reviewed") is not True or not row.get("reviewer"):
                raise ValueError("Review must identify a human reviewer")
            if row["decision"] not in ("accept", "reject") or (row["decision"] == "accept" and row["label"] not in LABELS):
                raise ValueError("Invalid review decision")
            latest[row["candidate_id"]] = row
    return latest


def save_decision(folder, candidate, reviewer, label=None):
    if label is not None and label not in LABELS:raise ValueError("Unknown reviewed label")
    row = {"candidate_id": candidate["candidate_id"], "candidate_sha256": fingerprint(candidate),
           "annotation_sha256": sha256(folder / "annotation.json"), "decision": "accept" if label else "reject",
           "label": label, "reviewer": reviewer, "human_reviewed": True,
           "reviewed_utc": datetime.now(timezone.utc).isoformat()}
    with (folder / "reviews.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def review(args):
    _, timing, video, _, candidates = load_annotation(args.session)
    reviewed = decisions(args.session, candidates)
    pending = [row for row in candidates if args.redo or row["candidate_id"] not in reviewed]
    if args.summary:
        print(json.dumps({"candidates": len(candidates), "pending": len(candidates) - len(reviewed),
                          "accepted": sum(row["decision"] == "accept" for row in reviewed.values()),
                          "rejected": sum(row["decision"] == "reject" for row in reviewed.values())}))
        return
    if not args.reviewer:raise ValueError("Identify the reviewer with --reviewer")
    with np.load(args.session / "teacher_points.npz", allow_pickle=False) as data:
        points, times = data["points"], data["timestamps"]
    capture = cv2.VideoCapture(str(video))
    try:
        for number, candidate in enumerate(pending):
            indices = np.flatnonzero((times >= candidate["start_seconds"]) & (times <= candidate["end_seconds"]))
            if not len(indices):raise ValueError("Candidate contains no frames")
            offset = 0
            while True:
                index = int(indices[offset])
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = capture.read()
                if not ok:raise OSError("Cannot replay candidate")
                h, w = image.shape[:2]
                for hand in points[index]:
                    if not hand.any():continue
                    for x, y, _ in hand:
                        cv2.circle(image, (round(x * w), round(y * h)), 2, (0, 200, 0), -1)
                lines = [f"{number + 1}/{len(pending)} suggested: {candidate['suggested_label']}",
                         "A accept suggestion | R reject | N skip | Q quit",
                         "Relabel: 1 neutral | 2 left | 3 right | 4 other", candidate["reason"]]
                # Review stays readable even for the original 320x240 dataset.
                image = cv2.resize(image, (max(640, w), max(480, h)))
                for line, text in enumerate(lines):
                    cv2.putText(image, text, (10, 24 + 24 * line), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
                cv2.imshow("Review mouse pseudo labels", image)
                delay = round((times[indices[min(offset + 1, len(indices) - 1)]] - times[index]) * 1000)
                key = cv2.waitKey(max(20, min(200, delay))) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty("Review mouse pseudo labels", cv2.WND_PROP_VISIBLE) < 1:return
                if key == ord("n"):break
                if key == ord("r"):
                    save_decision(args.session, candidate, args.reviewer);break
                if key == ord("a") and candidate["suggested_label"] in LABELS:
                    save_decision(args.session, candidate, args.reviewer, candidate["suggested_label"]);break
                if ord("1") <= key <= ord("4"):
                    save_decision(args.session, candidate, args.reviewer, LABELS[key - ord("1")]);break
                offset = (offset + 1) % len(indices)
    finally:
        capture.release();cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True);parser.add_argument("--reviewer")
    parser.add_argument("--summary", action="store_true");parser.add_argument("--redo", action="store_true")
    review(parser.parse_args())
