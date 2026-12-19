"""Check Python/native dependencies without activating a camera or the mouse."""
import importlib.metadata
import argparse
import json
import platform
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=180,
                        help="Native imports on shared cluster storage can be slow on first load")
    parser.add_argument("--client", action="store_true", help="Also initialize and verify the hand landmarks model")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    report = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "packages": {}, "checks": {}}
    for name in ("torch", "torchvision", "ultralytics", "opencv-python", "opencv-contrib-python",
                 "mediapipe", "PyYAML", "pyautogui", "huggingface-hub"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    commands = {
        "opencv": "import cv2; print(cv2.__version__)",
        "torch": ("import torch,json; print(json.dumps({'version':torch.__version__,"
                  "'cuda':torch.cuda.is_available(),'cuda_version':torch.version.cuda,"
                  "'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"),
    }
    if args.client:
        commands["hand_landmarks"] = (
            "import sys; sys.path.insert(0,'client'); "
            "from pathlib import Path; import hashlib,json; from hand_landmarks import HandLandmarks; "
            "p=Path('models/hand_landmarker.task'); "
            "s=json.loads(p.with_suffix('.source.json').read_text()); "
            "assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256']; "
            "model=HandLandmarks(p); model.close(); print('Model checksum and native initialization OK')")
    for name, command in commands.items():
        try:
            result = subprocess.run([sys.executable, "-c", command], capture_output=True,
                                    text=True, errors="replace", timeout=args.timeout)
            report["checks"][name] = {"ok": result.returncode == 0,
                                       "output": result.stdout.strip(), "error": result.stderr.strip()}
        except subprocess.TimeoutExpired:
            report["checks"][name] = {"ok": False, "error": f"Import timed out after {args.timeout} seconds"}
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if all(check["ok"] for check in report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
