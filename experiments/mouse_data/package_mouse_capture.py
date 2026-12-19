"""Package the portable annotation client; no raw recordings or student weights."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import zipfile

from ipn_data import sha256

FILES = ("record_mouse.py", "annotate_mouse.py", "review_mouse.py", "mouse_pseudo.py",
         "landmark_features.py", "ipn_data.py", "requirements-mouse-data.txt", "start_mouse_capture.cmd",
         "MOUSE_CAPTURE_QUICKSTART.md", "models/hand_landmarker.task", "models/hand_landmarker.source.json",
         "THIRD_PARTY_NOTICES.md")

# Distribution name -> repository source; the archive stays flat for the annotation client.
SOURCES = {
    "record_mouse.py": "experiments/legacy_pipeline/record_mouse.py",
    "annotate_mouse.py": "experiments/legacy_pipeline/annotate_mouse.py",
    "review_mouse.py": "experiments/legacy_pipeline/review_mouse.py",
    "mouse_pseudo.py": "experiments/legacy_pipeline/mouse_pseudo.py",
    "landmark_features.py": "experiments/legacy_pipeline/landmark_features.py",
    "ipn_data.py": "experiments/legacy_pipeline/ipn_data.py",
    "requirements-mouse-data.txt": "requirements/requirements-mouse-data.txt",
    "start_mouse_capture.cmd": "experiments/mouse_data/start_mouse_capture.cmd",
    "MOUSE_CAPTURE_QUICKSTART.md": "experiments/mouse_data/MOUSE_CAPTURE_QUICKSTART.md",
    "models/hand_landmarker.task": "models/hand_landmarker.task",
    "models/hand_landmarker.source.json": "models/hand_landmarker.source.json",
    "THIRD_PARTY_NOTICES.md": "docs/THIRD_PARTY_NOTICES.md",
}


def package(output):
    root = Path(__file__).resolve().parents[2]
    if output.exists():raise FileExistsError("Choose a new package filename")
    if tuple(SOURCES) != FILES:raise ValueError("Package file list changed; update FILES and SOURCES together")
    manifest = {"name": "gesture-mouse capture and annotation client", "schema": "mouse-capture-package-v1",
                "raw_recordings_included": False, "operating_system_mouse_input": False,
                "training_tools": "https://github.com/zxb3/gesture-mouse",
                "files": {name: sha256(root / source) for name, source in SOURCES.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, source in SOURCES.items():archive.write(root / source, name)
        archive.writestr("README.md", (root / SOURCES["MOUSE_CAPTURE_QUICKSTART.md"]).read_text(encoding="utf-8"))
        archive.writestr("package_manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"package": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("downloads/gesture_mouse_capture.zip"))
    package(parser.parse_args().output)
