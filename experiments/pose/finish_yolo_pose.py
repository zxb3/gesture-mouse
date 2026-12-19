"""One-shot wait, verified collection, preview export and CPU replay validation."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import json
from pathlib import Path
import subprocess
import sys

from ipn_data import sha256


def main():
    root = Path(__file__).resolve().parents[2]
    artifacts = root / "artifacts/ipn/yolo_pose_trial"
    def run(arguments):subprocess.run([sys.executable, "-X", "utf8", *arguments], cwd=root, check=True)
    run(["experiments/pose/collect_yolo_pose.py", "--watch"])
    export = root / "models/yolo_pose_experimental"
    if not export.exists():run(["experiments/pose/package_yolo_pose.py"])
    else:
        comparison = json.loads((artifacts / "runs/yolo_pose_comparison.json").read_text())
        assert sha256(export / "pose.pt") == comparison["pose_result"]["checkpoint_sha256"]
        assert sha256(export / "classifier.pt") == comparison["evidence"][2]["checkpoint_sha256"]
    video = root / "output/crop_preview_smoke.avi"
    if video.exists():
        run(["experiments/legacy_pipeline/demo_yolo_pose.py", "--video", str(video), "--headless", "--device", "cpu", "--pose-device", "cpu",
             "--events", "output/yolo_pose_preview_smoke.jsonl", "--metrics", "output/yolo_pose_preview_smoke_metrics.json"])
        events = [json.loads(line) for line in (root / "output/yolo_pose_preview_smoke.jsonl").read_text().splitlines()]
        assert len(events) == 16 and all(not row["window_ready"] for row in events[:-1]) and events[-1]["window_ready"]
        assert all(not row["system_input_sent"] for row in events)
        metrics = json.loads((root / "output/yolo_pose_preview_smoke_metrics.json").read_text())
        assert metrics["mediapipe_imported"] is False
        result = {"purpose": "software replay validation, not webcam/click accuracy",
                  "source": "16 sampled training frames encoded as MJPEG video",
                  "preview": metrics,
                  "mediapipe_imported": metrics["mediapipe_imported"],
                  "pose_sha256": sha256(root / "models/yolo_pose_experimental/pose.pt"),
                  "classifier_sha256": sha256(root / "models/yolo_pose_experimental/classifier.pt")}
        (artifacts / "preview_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Completed verified local export. No Git commit or push is performed by this one-shot runner.", flush=True)


if __name__ == "__main__":main()
