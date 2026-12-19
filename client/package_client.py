"""Build a small Windows webcam distribution without datasets or training dependencies."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    root = Path(__file__).resolve().parents[1]
    evidence = json.loads((root / "artifacts/experiments.json").read_text(encoding="utf-8"))
    if evidence["selection"]["selected"]["imgsz"] != 416:
        raise ValueError("Update the client launcher to the newly selected input size before packaging")
    selected = next(run for run in evidence["runs"] if run["imgsz"] == 416)
    checksum = hashlib.sha256((root / "models/best_416.pt").read_bytes()).hexdigest()
    if checksum != selected["checkpoint_sha256"]:
        raise ValueError("models/best_416.pt differs from the selected experiment checkpoint")
    # Distribution name -> repository source. The archive stays flat so the launchers and
    # client_paths.py need no per-layout rewriting inside the extracted folder.
    sources = {
        "01_setup_windows.cmd": "client/01_setup_windows.cmd",
        "02_start_camera.cmd": "client/02_start_camera.cmd",
        "setup_client.py": "client/setup_client.py",
        "run_client.py": "client/run_client.py",
        "demo.py": "client/demo.py",
        "control.py": "client/control.py",
        "finger_control.py": "client/finger_control.py",
        "hand_landmarks.py": "client/hand_landmarks.py",
        "client_paths.py": "client/client_paths.py",
        "camera_preview.py": "client/camera_preview.py",
        "doctor.py": "scripts/doctor.py",
        "best.pt": "models/best_416.pt",
        "models/hand_landmarker.task": "models/hand_landmarker.task",
        "models/hand_landmarker.source.json": "models/hand_landmarker.source.json",
        "models/MEDIAPIPE_LICENSE.txt": "models/MEDIAPIPE_LICENSE.txt",
        "requirements.txt": "requirements/requirements.txt",
        "requirements-windows.txt": "requirements/requirements-windows.txt",
        "DEMO_GUIDE.md": "docs/DEMO_GUIDE.md",
        "THIRD_PARTY_NOTICES.md": "docs/THIRD_PARTY_NOTICES.md",
        "interaction_lab.html": "client/interaction_lab.html",
        "interaction_trials.csv": "client/interaction_trials.csv",
    }
    output = root / "output/gesture_mouse_client.zip"
    output.parent.mkdir(exist_ok=True)
    manifest = {"model": "YOLO11n", "imgsz": 416, "checkpoint_sha256": checksum,
                "device": "cpu", "camera": 0, "target": "Windows x86_64 with Python 3.11-3.13",
                "control": "palm motion, index left button, middle right button, thumb scroll mode",
                "landmarks": json.loads((root / "models/hand_landmarker.source.json").read_text()),
                "new_computer_live_validation": "pending"}
    landmark_path = root / "models/hand_landmarker.task"
    if hashlib.sha256(landmark_path.read_bytes()).hexdigest() != manifest["landmarks"]["sha256"]:
        raise ValueError("Hand landmarks model checksum mismatch")
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, source in sources.items():
            path = root / source
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, f"gesture_mouse_client/{name}")
        archive.write(root / "client/CLIENT_README.md", "gesture_mouse_client/README.md")
        archive.writestr("gesture_mouse_client/client_manifest.json", json.dumps(manifest, indent=2) + "\n")
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(sources) + 2
    print(f"Client package: {output}\nSize: {output.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
