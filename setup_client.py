"""Install the Windows CPU client into a project-local virtual environment."""
import argparse
from pathlib import Path
import platform
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Show the installation plan without changing the environment")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if platform.system() != "Windows" or platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.error("This installer targets 64-bit Windows on Intel/AMD computers")
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error("Use 64-bit Python 3.11, 3.12 or 3.13 from https://www.python.org/downloads/windows/")
    for filename in ("best.pt", "demo.py", "control.py", "finger_control.py", "hand_landmarks.py",
                     "models/hand_landmarker.task", "models/hand_landmarker.source.json",
                     "requirements-windows.txt", "requirements.txt"):
        if not (root / filename).is_file():
            parser.error(f"Missing {filename}. Extract the entire client ZIP first.")
    target = root / ".venv/Scripts/python.exe"
    commands = [
        [str(target), "-m", "pip", "install", "--upgrade", "pip"],
        [str(target), "-m", "pip", "install", "torch==2.11.0", "torchvision==0.26.0",
         "--index-url", "https://download.pytorch.org/whl/cpu"],
        [str(target), "-m", "pip", "install", "-r", "requirements-windows.txt"],
        [str(target), "doctor.py", "--client"],
    ]
    print(f"Python: {sys.executable}\nClient folder: {root}\nDevice: CPU", flush=True)
    if args.check:
        for command in commands:
            print(subprocess.list2cmdline(command))
        return 0
    if not target.is_file():
        venv.EnvBuilder(with_pip=True).create(root / ".venv")
    for command in commands:
        print("\n" + subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=root, check=True)
    print("\nSetup complete. Run 02_start_camera.cmd. Press Space in the preview to enable the mouse.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        print(f"\nSetup stopped (exit {error.returncode}). Check the output above, then run setup again.", file=sys.stderr)
        raise SystemExit(error.returncode)
