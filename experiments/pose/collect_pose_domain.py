"""Observe, checksum and retrieve the TRAIN-only pose-domain adaptation."""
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
OUTPUT = ROOT / "artifacts/ipn/pose_domain_trial"


def ssh(code):
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)], text=True, timeout=60))


def collect(submission):
    code = '''from pathlib import Path
import json,hashlib,tarfile
r=Path(REMOTE)
plan=json.loads((r/"plan.json").read_text())
comparison=json.loads((r/"runs/domain_comparison.json").read_text())
files=["plan.json","submission.json","data/domain/domain_audit.json","runs/pose_result.json","runs/domain_comparison.json","runs/pose_domain/results.csv","runs/pose_domain/args.yaml","runs/pose_domain/weights/best.pt","data/ipn_yolo_2d/landmark_manifest.json","logs/domain-"+JOB+".log"]
files += ["runs/yolo_2d_tcn/"+name for name in ("config.json","history.jsonl","best_validation.json","fit.json","best.pt")]
archive=r/"domain_results.tar.gz"
with tarfile.open(archive,"w:gz") as package:
 for name in files:package.add(r/name,arcname=name)
 for name,wanted in plan["source_sha256"].items():
  assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted,name
  package.add(r/name,arcname="source/"+name)
print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"comparison":comparison}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    result = ssh(code)
    local = ROOT / "output/pose_domain_results.tar.gz"
    subprocess.run(["scp", f"107-ustc:{result['archive']}", str(local)], check=True)
    if sha256(local) != result["sha256"]:raise ValueError("Result archive hash mismatch")
    with tarfile.open(local) as package:
        for member in package.getmembers():
            if not member.isfile() or OUTPUT.resolve() not in (OUTPUT / member.name).resolve().parents:
                raise ValueError("Unsafe archive member")
        package.extractall(OUTPUT, filter="data")
    if sha256(OUTPUT / "runs/pose_domain/weights/best.pt") != result["comparison"]["pose_result"]["checkpoint_sha256"]:
        raise ValueError("Pose checkpoint mismatch")
    if sha256(OUTPUT / "runs/yolo_2d_tcn/best.pt") != result["comparison"]["evidence"][2]["checkpoint_sha256"]:
        raise ValueError("Action checkpoint mismatch")
    result.update(status="completed_and_verified", new_model_ready_for_mouse=False)
    (OUTPUT / "completed_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main(watch):
    submission = json.loads((OUTPUT / "submission.json").read_text())
    code = '''from pathlib import Path
import json,csv,subprocess
r=Path(REMOTE)
p=r/"runs/pose_domain/results.csv"
rows=list(csv.DictReader(p.open())) if p.exists() else []
history=r/"runs/yolo_2d_tcn/history.jsonl"
actions=[json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
query=subprocess.run(["squeue","--noheader","-j",JOB,"-o","%T"],capture_output=True,text=True)
audit=r/"data/domain/domain_audit.json"
counts=json.loads(audit.read_text())["ipn_pose_counts"] if audit.exists() else None
log=r/("logs/domain-"+JOB+".log")
tail=[]
if log.exists():
 with log.open("rb") as stream:
  stream.seek(max(0,log.stat().st_size-3000));tail=stream.read().decode(errors="replace").splitlines()[-2:]
print(json.dumps({"job_id":JOB,"queue_state":query.stdout.strip() if query.returncode==0 else "",
 "pose_epochs":len(rows),"pose_latest":rows[-1] if rows else None,"action_epochs":len(actions),
 "domain_counts":counts,"comparison_ready":(r/"runs/domain_comparison.json").exists(),"log_tail":tail}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    while True:
        result = ssh(code);result["observed_utc"] = datetime.now(timezone.utc).isoformat()
        (OUTPUT / "status.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if result["comparison_ready"]:collect(submission);return
        if not result["queue_state"]:raise RuntimeError("Adaptation ended before final comparison; inspect saved log tail")
        if not watch:return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--watch", action="store_true")
    main(parser.parse_args().watch)
