"""Launch the built-in webcam client; preview starts with mouse control paused."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from client_paths import HERE, REPO, models_dir, weights
from finger_control import DEFAULT_BEND_ANGLE, DEFAULT_RELEASE_ANGLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "msmf", "dshow"), default="auto")
    parser.add_argument("--preview", action="store_true", help="Show camera-only preview without loading the model")
    parser.add_argument("--probe", action="store_true", help="Read one camera frame and exit")
    parser.add_argument("--record", action="store_true", help="Save the annotated camera preview to runs/camera_preview.mp4")
    parser.add_argument("--check", action="store_true", help="Print the launch command without opening the camera")
    parser.add_argument("--bend-angle", type=float, default=DEFAULT_BEND_ANGLE)
    parser.add_argument("--release-angle", type=float, default=DEFAULT_RELEASE_ANGLE)
    parser.add_argument("--press-ms", type=float, default=70)
    parser.add_argument("--button-source", choices=("difference", "angles"), default="difference")
    parser.add_argument("--difference-press", type=float, default=20.)
    parser.add_argument("--difference-release", type=float, default=8.)
    args = parser.parse_args()
    command = [sys.executable, str(HERE / ("camera_preview.py" if args.preview or args.probe else "demo.py")),
               "--camera", str(args.camera), "--camera-backend", args.backend]
    if args.probe:
        command.append("--probe")
    if not (args.preview or args.probe):
        command.extend(["--weights", str(weights()), "--imgsz", "416", "--device", "cpu", "--mouse",
                        "--control", "fingers", "--landmark-model", str(models_dir() / "hand_landmarker.task"),
                        "--bend-angle", str(args.bend_angle), "--release-angle", str(args.release_angle),
                        "--press-ms", str(args.press_ms),
                        "--button-source", args.button_source,
                        "--difference-press", str(args.difference_press),
                        "--difference-release", str(args.difference_release),
                        "--metrics", str(REPO / "runs/live.json"), "--events", str(REPO / "runs/live_events.jsonl")])
        if args.record:
            command.extend(["--record", str(REPO / "runs/camera_preview.mp4")])
    print(subprocess.list2cmdline(command), flush=True)
    if args.check:
        return 0
    env = dict(os.environ, YOLO_OFFLINE="true", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    return subprocess.run(command, cwd=REPO, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
