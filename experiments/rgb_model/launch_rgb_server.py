"""One-shot server launcher: wait for this upload, verify it, then submit GPU jobs."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack(archive, root):
    root = root.resolve()
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            target = (root / member.name).resolve()
            if not member.isfile() or not target.is_relative_to(root):
                raise ValueError(f"Unexpected archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as incoming, target.open("wb") as output:
                shutil.copyfileobj(incoming, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=14400)
    args = parser.parse_args()
    root = args.root.resolve()
    state_path = root / "server_launch_status.json"
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous.get("training_job"):
            raise RuntimeError("Jobs were already submitted in this directory; inspect their status")
    lock = root / "server_launch.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    state = {"status": "waiting_for_upload", "pid": os.getpid(), "started_unix": time.time()}
    def save():
        state["updated_unix"] = time.time()
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)
    try:
        config = json.loads((root / "ipn_rgb_launch_20261129.json").read_text())
        data = root / "ipn_rgb_training_data.tar.gz"
        deadline = time.monotonic() + args.wait_seconds
        while True:
            state["uploaded_bytes"] = data.stat().st_size if data.exists() else 0
            state["expected_bytes"] = config["data_bytes"]
            save()
            if state["uploaded_bytes"] == config["data_bytes"]:
                break
            if state["uploaded_bytes"] > config["data_bytes"]:
                raise ValueError("Uploaded archive exceeds expected size")
            if time.monotonic() >= deadline:
                raise TimeoutError("Upload did not finish before the launch deadline; no GPU job submitted")
            time.sleep(20)
        state["status"] = "verifying_and_extracting"
        save()
        if checksum(data) != config["data_sha256"]:
            raise ValueError("Training data SHA-256 differs from the verified local package")
        unpack(root / "ipn_rgb_code_20261129.tar.gz", root)
        for name, expected in config["code_sha256"].items():
            if checksum(root / name) != expected:
                raise ValueError(f"Code snapshot differs: {name}")
        unpack(data, root)
        summary = json.loads((root / "data/ipn_rgb_ready/summary.json").read_text())
        if not summary["rgb_frames_verified"] or not summary["jpeg_inventory_verified"]:
            raise ValueError("Unverified dataset manifest")
        rows = [json.loads(line) for line in (root / "data/ipn_rgb_ready/clips.jsonl").read_text().splitlines()]
        paths = {root / "data/ipn_frames" / row["video"] / f"{row['video']}_{i:06d}.jpg"
                 for row in rows for i in row["frame_indices"]}
        if len(paths) != summary["sampled_unique_frames"] or not all(p.is_file() for p in paths):
            raise ValueError("Extracted frame inventory does not match the verified manifest")
        state.update(status="preparing_environment", verified_frames=len(paths), clips=len(rows),
                     data_sha256=config["data_sha256"], code_sha256=config["code_sha256"])
        save()
        python = root / ".venv/bin/python"
        if not python.exists():
            base = Path.home() / "miniconda3/envs/ai/bin/python"
            subprocess.run([str(base), "-m", "venv", "--system-site-packages", str(root / ".venv")], check=True)
        subprocess.run([str(python), "-c", "import torch,cv2,numpy; print(torch.__version__, cv2.__version__)"],
                       cwd=root, check=True)
        (root / "logs").mkdir(exist_ok=True)
        def submit(*options):
            value = subprocess.check_output(["sbatch", "--parsable", *options], cwd=root, text=True).strip()
            if not re.fullmatch(r"\d+(;[\w.-]+)?", value):
                raise ValueError(f"Unexpected sbatch result: {value}")
            return value.split(";")[0]
        state["training_job"] = submit("experiments/rgb_model/train_rgb.slurm")
        state["status"] = "training_submitted"
        save()
        state["evaluation_job"] = submit(f"--dependency=afterok:{state['training_job']}", "experiments/rgb_model/evaluate_rgb.slurm")
        state["status"] = "submitted"
        save()
        print(json.dumps(state), flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error))
        save()
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
