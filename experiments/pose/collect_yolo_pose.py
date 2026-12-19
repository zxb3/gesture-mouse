"""Observe the pose/action pipeline and retrieve completed frozen evidence."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

from ipn_data import sha256

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/ipn/yolo_pose_trial"


def ssh_python(code):
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)], text=True, timeout=60))


def collect(submission):
    code = '''import pathlib,json,hashlib,tarfile
root=pathlib.Path(REMOTE)
plan=json.loads((root/"plan.json").read_text())
comparison=json.loads((root/"runs/yolo_pose_comparison.json").read_text())
assert comparison["test_opened"] is False
files=["plan.json","submission.json","data/hand_pose/dataset_audit.json","data/hand_pose/hand_pose.yaml", "runs/yolo_pose_comparison.json", "runs/pose_result.json", "runs/pose_hand_seed42/results.csv","runs/pose_hand_seed42/args.yaml","runs/pose_hand_seed42/weights/best.pt", "data/ipn_yolo_2d/landmark_manifest.json","data/ipn_mp_2d/landmark_manifest.json","logs/yolopose-"+JOB+".log"]
if (root/"run_path_mapping.json").exists():files.append("run_path_mapping.json")
for variant in ("mp_2d_tcn","yolo_2d_tcn"):
 files += ["runs/"+variant+"/"+name for name in ("config.json","history.jsonl","best_validation.json","best.pt","fit.json")]
archive=root/"yolo_pose_results.tar.gz"
with tarfile.open(archive,"w:gz") as package:
 for name in files:package.add(root/name,arcname=name)
 for name,wanted in plan["source_sha256"].items():
  assert hashlib.sha256((root/name).read_bytes()).hexdigest()==wanted,name
  package.add(root/name,arcname="source/"+name)
print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(), "bytes":archive.stat().st_size,"comparison":comparison}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    result = ssh_python(code)
    archive = ROOT / "output/yolo_pose_results_20261130.tar.gz"
    subprocess.run(["scp", "-o", "BatchMode=yes", f"107-ustc:{result['archive']}", str(archive)], check=True)
    if sha256(archive) != result["sha256"]:raise ValueError("Result archive checksum mismatch")
    with tarfile.open(archive) as package:
        for member in package.getmembers():
            if not member.isfile() or OUTPUT.resolve() not in (OUTPUT / member.name).resolve().parents:
                raise ValueError("Unsafe archive member")
        package.extractall(OUTPUT, filter="data")
    for row, run in zip(result["comparison"]["evidence"][1:], ("mp_2d_tcn", "yolo_2d_tcn")):
        if sha256(OUTPUT / f"runs/{run}/best.pt") != row["checkpoint_sha256"]:raise ValueError("Classifier hash mismatch")
    if sha256(OUTPUT / "runs/pose_hand_seed42/weights/best.pt") != result["comparison"]["pose_result"]["checkpoint_sha256"]:
        raise ValueError("Pose checkpoint hash mismatch")
    result.update(status="completed_and_verified", new_model_ready_for_mouse=False)
    (OUTPUT / "completed_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main(watch):
    submission = json.loads((OUTPUT / "submission.json").read_text())
    code = '''import pathlib,json,subprocess,csv
root=pathlib.Path(REMOTE)
pose=root/"runs/pose_hand_seed42/results.csv"
rows=list(csv.DictReader(pose.open())) if pose.exists() else []
last={k.strip():v.strip() for k,v in rows[-1].items()} if rows else None
actions={}
for name in ("mp_2d_tcn","yolo_2d_tcn"):
 path=root/("runs/"+name+"/history.jsonl")
 history=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
 actions[name]={"epochs":len(history),"latest":history[-1] if history else None}
query=subprocess.run(["squeue","--noheader","-j",JOB,"-o","%T"],capture_output=True,text=True)
log=root/("logs/yolopose-"+JOB+".log")
tail=[]
if log.exists():
 with log.open("rb") as stream:
  stream.seek(max(0,log.stat().st_size-5000));tail=stream.read().decode(errors="replace").splitlines()[-2:]
cache=root/"data/ipn_yolo_2d/landmark_manifest.json"
print(json.dumps({"job_id":JOB,"queue_state":query.stdout.strip() if query.returncode==0 else "",
 "pose_epochs_completed":len(rows),"pose_latest":last,"actions":actions,
 "pose_cache":json.loads(cache.read_text()) if cache.exists() else None,
 "comparison_ready":(root/"runs/yolo_pose_comparison.json").exists(),"log_tail":tail}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    while True:
        result = ssh_python(code);result["observed_utc"] = datetime.now(timezone.utc).isoformat()
        (OUTPUT / "status.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if result["comparison_ready"]:collect(submission);return
        if not result["queue_state"]:raise RuntimeError("Job ended before final comparison; inspect saved log tail")
        if not watch:return
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--watch", action="store_true")
    main(parser.parse_args().watch)
