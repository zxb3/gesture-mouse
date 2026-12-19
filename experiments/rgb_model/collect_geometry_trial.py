"""Observe the frozen geometry job and verify/download its completed evidence."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/ipn/geometry_trial"


def ssh_python(code):
    command = "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                                               "107-ustc", command], text=True, timeout=60))


def observe(submission):
    code = '''import pathlib,json,subprocess
root=pathlib.Path(REMOTE)
history=root/"runs/geometry_temporal_seed42/history.jsonl"
rows=[json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
best=root/"runs/geometry_temporal_seed42/best_validation.json"
val=json.loads(best.read_text()) if best.exists() else None
query=subprocess.run(["squeue","--noheader","-j",JOB,"-o","%T"],text=True,capture_output=True)
queue=query.stdout.strip() if query.returncode==0 else ""
comparison=root/"runs/geometry_comparison.json"
log=root/("logs/geometry-"+JOB+".log")
print(json.dumps({"job_id":JOB,"queue_state":queue,"epochs_completed":len(rows),
 "last_epoch":rows[-1] if rows else None,"best_validation_macro_f1":val["macro_f1"] if val else None,
 "comparison_ready":comparison.exists(),"log_tail":log.read_text().splitlines()[-3:] if log.exists() else []}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    state = ssh_python(code)
    state["observed_utc"] = datetime.now(timezone.utc).isoformat()
    (ARTIFACTS / "status.json").write_text(json.dumps(state, indent=2) + "\n")
    return state


def collect(submission):
    code = '''import pathlib,json,tarfile,hashlib
root=pathlib.Path(REMOTE)
comparison=json.loads((root/"runs/geometry_comparison.json").read_text())
assert comparison["test_opened_in_this_trial"] is False
plan=json.loads((root/"plan.json").read_text())
files=["plan.json","submission.json","runs/geometry_comparison.json","runs/geometry_fit.json",
 "logs/geometry-"+JOB+".log"]
files += ["runs/geometry_temporal_seed42/"+name for name in ("best.pt","config.json","history.jsonl","best_validation.json")]
archive=root/"geometry_results.tar.gz"
with tarfile.open(archive,"w:gz") as package:
 for name in files:package.add(root/name,arcname=name)
 for name,expected in plan["source_sha256"].items():
  path=root/name
  assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
  package.add(path,arcname="source/"+name)
print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
 "bytes":archive.stat().st_size,"comparison":comparison}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    report = ssh_python(code)
    archive = ROOT / "output/geometry_results_20261130.tar.gz"
    subprocess.run(["scp", "-o", "BatchMode=yes", f"107-ustc:{report['archive']}", str(archive)], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Downloaded archive checksum mismatch")
    destination = ARTIFACTS.resolve()
    with tarfile.open(archive) as package:
        for member in package.getmembers():
            target = (destination / member.name).resolve()
            if destination not in target.parents or not member.isfile():
                raise ValueError("Unsafe result archive member")
        package.extractall(destination, filter="data")
    checkpoint = destination / "runs/geometry_temporal_seed42/best.pt"
    expected = report["comparison"]["evidence"][1]["checkpoint_sha256"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError("Selected checkpoint hash differs from comparison")
    report.update(status="completed_and_verified", new_model_ready_for_mouse=False)
    (ARTIFACTS / "completed_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    submission = json.loads((ARTIFACTS / "submission.json").read_text())
    while True:
        state = observe(submission)
        print(json.dumps(state), flush=True)
        if state["comparison_ready"]:
            collect(submission)
            return
        if not state["queue_state"]:
            raise RuntimeError("Job ended before producing completed comparison; inspect saved log tail")
        if not args.watch:
            return
        time.sleep(45)


if __name__ == "__main__":
    main()
