"""Build a small Windows webcam distribution without datasets or training dependencies."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    root = Path(__file__).resolve().parent
    evidence = json.loads((root / "artifacts/experiments.json").read_text(encoding="utf-8"))
    if evidence["selection"]["selected"]["imgsz"] != 416:
        raise ValueError("Update the client launcher to the newly selected input size before packaging")
    selected = next(run for run in evidence["runs"] if run["imgsz"] == 416)
    checksum = hashlib.sha256((root / "best.pt").read_bytes()).hexdigest()
    if checksum != selected["checkpoint_sha256"]:
        raise ValueError("best.pt differs from the selected experiment checkpoint")
    filenames = ("01_setup_windows.cmd", "02_start_camera.cmd", "setup_client.py", "run_client.py",
                 "demo.py", "control.py", "finger_control.py", "hand_landmarks.py",
                 "models/hand_landmarker.task", "models/hand_landmarker.source.json",
                 "models/MEDIAPIPE_LICENSE.txt",
                 "camera_preview.py", "doctor.py", "best.pt",
                 "requirements.txt", "requirements-windows.txt", "DEMO_GUIDE.md",
                 "THIRD_PARTY_NOTICES.md", "interaction_lab.html", "interaction_trials.csv")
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
        for name in filenames:
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, f"gesture_mouse_client/{name}")
        archive.write(root / "CLIENT_README.md", "gesture_mouse_client/README.md")
        archive.writestr("gesture_mouse_client/client_manifest.json", json.dumps(manifest, indent=2) + "\n")
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(filenames) + 2
    print(f"Client package: {output}\nSize: {output.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
