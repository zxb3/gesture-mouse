"""Package code, measured evidence, report and trained weights for course review."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def package(root, output):
    required = [root / "models/best_416.pt", root / "artifacts/experiments.json",
                root / "output/pdf/gesture_mouse_report.pdf"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    files = set()
    for suffix in ("*.py", "*.md", "*.txt", "*.sh", "*.slurm", "*.ps1", "*.cmd", "*.csv", "*.html"):
        files.update(root.glob(suffix))
    files.add(root / ".gitignore")
    files.add(root / ".gitattributes")
    files.update(root.glob("tests/*.py"))
    for folder in ("client", "scripts", "requirements", "docs", "experiments"):
        files.update(path for path in (root / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    files.update(path for path in (root / "artifacts").rglob("*") if path.is_file())
    files.update(path for path in (root / "models").rglob("*") if path.is_file())
    files.update(required)
    files.update(root.glob("runs/windows_*.json"))
    for run in (root / "runs/gesture_mouse").iterdir():
        if run.is_file() and run.suffix == ".json":
            files.add(run)
        elif run.is_dir():
            files.update(path for path in run.iterdir()
                         if path.is_file() and path.suffix in {".yaml", ".json", ".csv", ".png", ".jpg"})
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, f"gesture_mouse/{path.relative_to(root).as_posix()}")
    with ZipFile(output, "r") as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Submission ZIP integrity check failed")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/gesture_mouse_submission.zip"))
    args = parser.parse_args()
    count = package(Path(__file__).resolve().parent, args.output)
    print(f"Packaged {count} files: {args.output.resolve()}")
