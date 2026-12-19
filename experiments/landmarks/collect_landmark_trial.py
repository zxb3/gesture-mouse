"""Observe and retrieve the completed validation-only landmark experiments."""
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
OUTPUT = ROOT / "artifacts/ipn/landmark_trial"


def ssh_python(code):
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)], text=True, timeout=60))


def collect(submission):
    code = '''import pathlib,json,hashlib,tarfile
root=pathlib.Path(REMOTE)
plan=json.loads((root/"plan.json").read_text())
comparison=json.loads((root/"runs/landmark_comparison.json").read_text())
assert comparison["test_opened_in_trial"] is False
files=["plan.json","submission.json","runs/landmark_comparison.json","data/landmarks/landmark_manifest.json","logs/landmarks-"+JOB+".log"]
for variant in ("mean","temporal"):
 files += ["runs/"+variant+"_seed42/"+name for name in ("config.json","history.jsonl","best_validation.json","best.pt","fit.json")]
archive=root/"landmark_results.tar.gz"
with tarfile.open(archive,"w:gz") as package:
 for name in files:package.add(root/name,arcname=name)
 for name,wanted in plan["source_sha256"].items():
  assert hashlib.sha256((root/name).read_bytes()).hexdigest()==wanted,name
  package.add(root/name,arcname="source/"+name)
print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
 "bytes":archive.stat().st_size,"comparison":comparison}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    report = ssh_python(code)
    local = ROOT / "output/landmark_results_20261130.tar.gz"
    subprocess.run(["scp", "-o", "BatchMode=yes", f"107-ustc:{report['archive']}", str(local)], check=True)
    if sha256(local) != report["sha256"]:raise ValueError("Result archive checksum mismatch")
    with tarfile.open(local) as package:
        for member in package.getmembers():
            if not member.isfile() or OUTPUT.resolve() not in (OUTPUT / member.name).resolve().parents:
                raise ValueError("Unsafe result archive member")
        package.extractall(OUTPUT, filter="data")
    for row in report["comparison"]["evidence"][1:]:
        variant = "mean" if row["name"].endswith("mean") else "temporal"
        if sha256(OUTPUT / f"runs/{variant}_seed42/best.pt") != row["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint checksum mismatch")
    report.update(status="completed_and_verified", new_model_ready_for_mouse=False)
    (OUTPUT / "completed_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main(watch):
    submission = json.loads((OUTPUT / "submission.json").read_text())
    code = '''import pathlib,json,subprocess
root=pathlib.Path(REMOTE)
progress={}
for variant in ("mean","temporal"):
 path=root/("runs/"+variant+"_seed42/history.jsonl")
 rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
 progress[variant]={"epochs":len(rows),"latest":rows[-1] if rows else None}
query=subprocess.run(["squeue","--noheader","-j",JOB,"-o","%T"],capture_output=True,text=True)
log=root/("logs/landmarks-"+JOB+".log")
print(json.dumps({"job_id":JOB,"queue_state":query.stdout.strip() if query.returncode==0 else "",
 "progress":progress,"comparison_ready":(root/"runs/landmark_comparison.json").exists(),
 "log_tail":log.read_text().splitlines()[-2:] if log.exists() else []}))
'''.replace("REMOTE", repr(submission["remote_root"])).replace("JOB", repr(submission["job_id"]))
    while True:
        status = ssh_python(code)
        status["observed_utc"] = datetime.now(timezone.utc).isoformat()
        (OUTPUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status), flush=True)
        if status["comparison_ready"]:
            collect(submission);return
        if not status["queue_state"]:raise RuntimeError("Job ended before writing comparison; inspect saved log tail")
        if not watch:return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    main(parser.parse_args().watch)
