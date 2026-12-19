"""Check the MediaPipe action job and collect its verified experiment evidence."""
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

from ipn_data import sha256
from summarize_mediapipe_ablation import SEEDS, VIEWS, summarize

ARTIFACTS = Path("artifacts/ipn/mediapipe_ablation")


def remote_python(code):
    job = json.loads((ARTIFACTS / "submission.json").read_text())
    header = f"from pathlib import Path\nroot = Path({job['remote_root']!r})\njob = {job['job_id']!r}\n"
    command = "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(header + code)
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "107-ustc", command],
                                              text=True, timeout=45))


def status():
    return remote_python('''
import json, subprocess
runs = sorted((root/'runs').glob('*/history.jsonl'))
progress = {}
for path in runs:
    lines = path.read_text().splitlines()
    progress[path.parent.name] = len(lines)
queue = subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
log = root/'logs'/f'action-{job}.log'
if log.exists():
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-1200)); tail=f.read().decode(errors='replace').splitlines()[-2:]
else:
    tail=[]
print(json.dumps({'job':job,'queue':queue,'epochs':progress,'latest':tail,
                  'comparison_ready':(root/'runs/comparison.json').is_file()}))
''')


def collect():
    result = remote_python('''
import hashlib, json, tarfile
plan = json.loads((root/'plan.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
for name, digest in plan['source_sha256'].items():
    assert sha(root/name)==digest, name
archive = root/'mediapipe_ablation_results.tar.gz'
with tarfile.open(archive,'w:gz') as package:
    package.add(root/'runs/comparison.json', arcname='runs/comparison.json')
    for view in plan['views']:
        for seed in plan['seeds']:
            run = f'runs/{view}_{seed}'
            for name in ('config.json','best_validation.json','fit.json','history.jsonl','best.pt'):
                package.add(root/run/name, arcname=f'{run}/{name}')
    for name in plan['source_sha256']:
        package.add(root/name, arcname=f'source/{name}')
    name = f'logs/action-{job}.log'
    package.add(root/name, arcname=name)
print(json.dumps({'archive':str(archive),'archive_sha256':sha(archive)}))
''')
    archive = Path("output/mediapipe_ablation_results.tar.gz")
    subprocess.run(["scp", f"107-ustc:{result['archive']}", str(archive)], check=True)
    if sha256(archive) != result["archive_sha256"]:
        raise ValueError("Result archive checksum mismatch")
    allowed = {f"runs/{view}_{seed}/{name}" for view in VIEWS for seed in SEEDS
               for name in ("config.json", "best_validation.json", "fit.json", "history.jsonl", "best.pt")}
    plan = json.loads((ARTIFACTS / "plan.json").read_text())
    submission = json.loads((ARTIFACTS / "submission.json").read_text())
    allowed.update(f"source/{name}" for name in plan["source_sha256"])
    allowed.update({"runs/comparison.json", f"logs/action-{submission['job_id']}.log"})
    with tarfile.open(archive) as package:
        members = package.getmembers()
        if any(not member.isfile() for member in members) or len(members) != len(allowed) or {m.name for m in members} != allowed:
            raise ValueError("Unexpected result archive layout")
        package.extractall(ARTIFACTS, filter="data")
    for name, digest in plan["source_sha256"].items():
        if sha256(ARTIFACTS / "source" / name) != digest:
            raise ValueError("Training source checksum mismatch")
    comparison = summarize(ARTIFACTS / "runs")
    if comparison != json.loads((ARTIFACTS / "runs/comparison.json").read_text()):
        raise ValueError("Local and server summaries differ")
    result["status"] = "complete_and_verified"
    result["verified_action_checkpoints"] = len(VIEWS) * len(SEEDS)
    (ARTIFACTS / "retrieval.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "collect"))
    args = parser.parse_args()
    print(json.dumps(status() if args.command == "status" else collect()))
