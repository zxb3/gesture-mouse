"""One-shot verified upload/submission after the local CPU extraction finishes."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

from ipn_data import sha256
from landmark_features import load_cache

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "dl/final_lab/gesture_mouse_landmarks_20261130"
FILES = ("experiments/legacy_pipeline/landmark_features.py", "experiments/legacy_pipeline/landmark_model.py", "experiments/legacy_pipeline/extract_landmarks.py", "experiments/legacy_pipeline/audit_landmarks.py",
         "experiments/landmarks/train_landmarks.py", "experiments/landmarks/summarize_landmark_trial.py", "experiments/landmarks/train_landmarks.slurm",
         "experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/ipn_data.py", "experiments/legacy_pipeline/crop_rgb.py", "tests/test_landmarks.py")


def ssh_python(script):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "107-ustc",
                                    "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(script)], text=True)


def launch(cache):
    output = ROOT / "artifacts/ipn/landmark_trial"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "submission.json").exists():
        print((output / "submission.json").read_text());return
    manifest = ROOT / "data/ipn_rgb_ready/clips.jsonl"
    metadata, _, _ = load_cache(cache, sha256(manifest))
    archive = ROOT / "output/landmark_training_20261130.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        for name in FILES:package.add(ROOT / name, arcname=name)
        for name in ("landmarks.npz", "landmark_manifest.json"):
            package.add(cache / name, arcname="data/landmarks/" + name)
    plan = {"experiment": "pretrained hand landmarks plus random mean/causal-TCN gesture classifiers",
            "date": "2026-11-30", "primary_metric": "validation macro-F1", "test_opened": False,
            "epochs": 50, "batch": 16, "seed": 42, "variants": ["mean", "temporal"],
            "manifest_sha256": sha256(manifest), "cache_metadata": metadata,
            "data_origin": "local Windows CPU, frozen MediaPipe IMAGE-mode predictions on original IPN train/val RGB",
            "classifier_initialization": "random; landmark estimator pretrained and frozen",
            "source_sha256": {name: sha256(ROOT / name) for name in FILES},
            "archive_sha256": sha256(archive)}
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    ssh_python("from pathlib import Path\nr=Path.home()/" + repr(REMOTE) + "\n(r/'logs').mkdir(parents=True,exist_ok=True)")
    for local, name in ((archive, "training_upload.tar.gz"), (output / "plan.json", "plan_upload.json")):
        subprocess.run(["scp", "-o", "BatchMode=yes", str(local), f"107-ustc:{REMOTE}/{name}"], check=True)
    script = '''import pathlib,json,hashlib,tarfile,subprocess,py_compile
root=pathlib.Path.home()/REMOTE
submission=root/"submission.json"
if submission.exists():
 print(submission.read_text());raise SystemExit
plan=json.loads((root/"plan_upload.json").read_text())
archive=root/"training_upload.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest()==plan["archive_sha256"]
if (root/"plan.json").exists():assert json.loads((root/"plan.json").read_text())==plan
with tarfile.open(archive) as package:
 for member in package.getmembers():
  assert member.isfile() and root.resolve() in (root/member.name).resolve().parents
 package.extractall(root)
for name,wanted in plan["source_sha256"].items():
 path=root/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==wanted,name
 if path.suffix==".py":py_compile.compile(str(path),doraise=True)
assert hashlib.sha256((root/"data/landmarks/landmarks.npz").read_bytes()).hexdigest()==plan["cache_metadata"]["data_sha256"]
manifest=root.parent/"gesture_mouse_rgb_20261129/data/ipn_rgb_ready/clips.jsonl"
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==plan["manifest_sha256"]
subprocess.run(["bash","-n",str(root/"experiments/landmarks/train_landmarks.slurm")],check=True)
(root/"plan.json").write_text(json.dumps(plan,indent=2)+"\\n")
job=subprocess.check_output(["sbatch","--parsable","experiments/landmarks/train_landmarks.slurm"],cwd=root,text=True).strip()
result={"job_id":job,"remote_root":str(root),"status":"submitted","plan":plan}
submission.write_text(json.dumps(result,indent=2)+"\\n")
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    submission = json.loads(ssh_python(script))
    (output / "submission.json").write_text(json.dumps(submission, indent=2) + "\n")
    print(json.dumps({"job_id": submission["job_id"], "cache_frames": metadata["frames"],
                      "archive_bytes": archive.stat().st_size}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/ipn_landmarks_20261130")
    parser.add_argument("--wait-for-cache", action="store_true")
    args = parser.parse_args()
    while args.wait_for_cache:
        path = args.cache / "landmark_manifest.json"
        if path.exists() and json.loads(path.read_text())["status"] == "complete":break
        print("Waiting for this extraction to finish", flush=True)
        time.sleep(30)
    launch(args.cache)
