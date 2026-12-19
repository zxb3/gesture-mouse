"""Sequential, resumable RGB experiments followed by validation selection and test.

This launcher starts work now; it is not a recurring or scheduled automation.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ipn_data import sha256


def alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        api.OpenProcess.restype = wintypes.HANDLE
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = api.OpenProcess(0x1000, False, pid)
        if handle:
            api.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def write_status(root, status):
    temporary = root / "experiment_status.json.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(root / "experiment_status.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/rgb"))
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb_ready/clips.jsonl"))
    parser.add_argument("--frames", type=Path, default=Path("data/ipn_frames"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=160)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source_hashes = {name: sha256(root / name) for name in ("experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/ipn_data.py")}
    args.runs = args.runs.resolve()
    args.manifest = args.manifest.resolve()
    args.frames = args.frames.resolve()
    manifest_hash = sha256(args.manifest)
    plans = []
    for variant in ("frame", "mean", "temporal"):
        output = args.runs / f"{variant}_seed42"
        if output.exists():
            config = json.loads((output / "config.json").read_text())
            for key, expected in (("variant", variant), ("manifest_sha256", manifest_hash), ("seed", 42),
                                  ("epochs", args.epochs), ("imgsz", args.imgsz), ("batch", args.batch)):
                if config[key] != expected:
                    raise ValueError(f"Existing experiment differs for {key}: {output}")
            history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()] if (output / "history.jsonl").exists() else []
            if history and history[-1]["epoch"] == args.epochs and (output / "best.pt").is_file():
                print(f"Already complete: {variant}", flush=True)
                continue
            if not (output / "last.pt").is_file():
                raise ValueError(f"Incomplete run has no resumable checkpoint: {output}")
        command = [sys.executable, "-X", "utf8", str(root / "experiments/legacy_pipeline/train_rgb.py"), "train",
                   "--manifest", str(args.manifest), "--frames", str(args.frames), "--variant", variant,
                   "--imgsz", str(args.imgsz), "--epochs", str(args.epochs), "--batch", str(args.batch),
                   "--workers", str(args.workers), "--threads", str(args.threads), "--device", args.device,
                   "--output", str(output)]
        if output.exists():
            command.append("--resume")
        plans.append((variant, command))
    selection = args.runs / "selection.json"
    if plans and any((args.runs / f"{variant}_test").exists() for variant in ("frame", "mean", "temporal")):
        raise ValueError("Test results already exist; use a new root for additional training")
    if selection.exists():
        if plans:
            raise ValueError("Selection is already frozen; use a new experiment root for further training")
        frozen = json.loads(selection.read_text())
        for candidate in frozen["candidates"]:
            if candidate["checkpoint_sha256"] != sha256(candidate["checkpoint"]):
                raise ValueError("Frozen selection checkpoint has changed")
    if not selection.exists():
        plans.append(("validation_selection", [sys.executable, "-X", "utf8", str(root / "experiments/rgb_model/select_rgb_model.py"),
                                                "--runs", str(args.runs), "--output", str(selection)]))
    for variant in ("frame", "mean", "temporal"):
        output = args.runs / f"{variant}_test"
        if output.exists():
            record = json.loads((output / "metrics.json").read_text())
            if record.get("checkpoint_sha256") != sha256(args.runs / f"{variant}_seed42/best.pt"):
                raise ValueError(f"Existing test results do not match the checkpoint: {output}")
            continue
        plans.append((f"{variant}_test", [sys.executable, "-X", "utf8", str(root / "experiments/legacy_pipeline/train_rgb.py"), "evaluate",
                                          "--manifest", str(args.manifest), "--frames", str(args.frames),
                                          "--checkpoint", str(args.runs / f"{variant}_seed42/best.pt"),
                                          "--split", "test", "--batch", str(args.batch), "--workers", str(args.workers),
                                          "--device", args.device, "--output", str(output)]))
    if args.dry_run:
        for name, command in plans:
            print(json.dumps({"stage": name, "command": command}))
        return
    args.runs.mkdir(parents=True, exist_ok=True)
    lock = args.runs / "experiment.lock"
    if lock.exists():
        previous = json.loads(lock.read_text())
        if alive(previous["pid"]) or (previous.get("child_pid") and alive(previous["child_pid"])):
            raise RuntimeError("An experiment process is already running; inspect experiment_status.json")
        lock.unlink()
    with lock.open("x") as stream:
        stream.write(json.dumps({"pid": os.getpid()}))
    status = {"status": "running", "pid": os.getpid(), "device": args.device,
              "started_unix": time.time(), "test_used_for_selection": False, "source_sha256": source_hashes}
    child = None
    try:
        for stage, command in plans:
            if any(sha256(root / name) != digest for name, digest in source_hashes.items()):
                raise RuntimeError("Training source changed during experiments; review before continuing")
            status.update(stage=stage, command=command)
            write_status(args.runs, status)
            print(json.dumps({"starting": stage, "command": command}), flush=True)
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            child = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", creationflags=flags)
            lock.write_text(json.dumps({"pid": os.getpid(), "child_pid": child.pid}))
            status["child_pid"] = child.pid
            with (args.runs / f"{stage}.log").open("a", encoding="utf-8") as log:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    print(line.rstrip(), flush=True)
                    try:
                        row = json.loads(line)
                        if "epoch" in row:
                            status["progress"] = row
                            write_status(args.runs, status)
                    except json.JSONDecodeError:
                        pass
            code = child.wait()
            child.stdout.close()
            if code:
                raise RuntimeError(f"{stage} failed with exit code {code}; see stage log")
            status.pop("progress", None)
        status.update(status="completed", finished_unix=time.time())
        write_status(args.runs, status)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        status.update(status="stopped", error=str(error))
        write_status(args.runs, status)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
