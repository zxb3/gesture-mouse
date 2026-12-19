"""Resolve client assets both in the repository checkout and inside the extracted client ZIP.

The ZIP is a flat folder: scripts sit next to ``best.pt``, ``models/`` and the requirements files.
In the repository the same files live in ``client/``, ``models/``, ``requirements/`` and
``scripts/``, so every lookup falls back from the repository location to the flat one.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "experiments").is_dir() else HERE


def models_dir():
    return REPO / "models"


def weights():
    """Selected 416 checkpoint: models/best_416.pt in the repository, best.pt in the ZIP."""
    candidate = REPO / "models/best_416.pt"
    return candidate if candidate.is_file() else HERE / "best.pt"


def requirements(name):
    candidate = REPO / "requirements" / name
    return candidate if candidate.is_file() else HERE / name


def doctor():
    candidate = REPO / "scripts/doctor.py"
    return candidate if candidate.is_file() else HERE / "doctor.py"
