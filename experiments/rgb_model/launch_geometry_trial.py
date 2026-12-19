"""Freeze and submit the validation-only box-geometry ablation via SSH."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[2]
FILES = ("experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/ipn_data.py", "experiments/legacy_pipeline/crop_rgb.py", "experiments/rgb_model/diagnose_rgb_fit.py",
         "experiments/rgb_model/summarize_geometry_trial.py", "experiments/rgb_model/geometry_rgb.slurm", "tests/test_geometry_rgb.py")
REMOTE = "dl/final_lab/gesture_mouse_rgb_geometry_20261130"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ssh(command):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                                    "107-ustc", command], text=True)


def main():
    output = ROOT / "artifacts/ipn/geometry_trial"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "submission.json").exists():
        print((output / "submission.json").read_text())
        return
    plan = {"experiment": "crop temporal plus box geometry", "date": "2026-11-30",
            "primary_metric": "validation macro-F1", "test_opened_in_trial": False,
            "epochs": 50, "imgsz": 160, "batch": 16, "seed": 42,
            "baseline": "gesture_mouse_rgb_crop_v2_20261129/runs/crop_temporal_seed42",
            "manifest_sha256": "73f9018894b4504dd762e855400ca6d0f19c6198e15f61bdcb87ce742c1fe2eb",
            "input_pipeline_sha256": "86a8d548f63bb9db3c2d0d485cf180319e68a9b101f251a9ee0c69a716181eaf",
            "geometry": "current crop-box centered cx/cy, log scale, observed mask; missing all zero",
            "initialization": "same random RGB weights and RNG sequence; geometry projection initially zero",
            "extra_parameters": 512, "local_tests_passed": 51,
            "source_sha256": {name: digest(ROOT / name) for name in FILES}}
    package = ROOT / "output/geometry_source_20261130.tar.gz"
    package.parent.mkdir(exist_ok=True)
    with tarfile.open(package, "w:gz") as archive:
        for name in FILES:
            archive.add(ROOT / name, arcname=name)
    plan["code_archive_sha256"] = digest(package)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    ssh(f"mkdir -p {shlex.quote(REMOTE)}/logs")
    subprocess.run(["scp", "-o", "BatchMode=yes", str(package),
                    f"107-ustc:{REMOTE}/source.tar.gz"], check=True)
    subprocess.run(["scp", "-o", "BatchMode=yes", str(output / "plan.json"),
                    f"107-ustc:{REMOTE}/plan_upload.json"], check=True)
    # The server writes submission immediately after sbatch, so reconnecting cannot duplicate a job.
    script = '''import hashlib,json,pathlib,subprocess,tarfile,py_compile
root=pathlib.Path.home()/REMOTE
submission=root/"submission.json"
if submission.exists():
 print(submission.read_text());raise SystemExit
plan=json.loads((root/"plan_upload.json").read_text())
archive=root/"source.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest()==plan["code_archive_sha256"]
if (root/"plan.json").exists():
 assert json.loads((root/"plan.json").read_text())==plan,"Existing snapshot differs"
with tarfile.open(archive) as package:
 for member in package.getmembers():
  target=(root/member.name).resolve()
  assert root.resolve() in target.parents and member.isfile(),"Unsafe archive member"
 package.extractall(root)
for name,expected in plan["source_sha256"].items():
 path=root/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
 if path.suffix==".py":py_compile.compile(str(path),doraise=True)
subprocess.run(["bash","-n",str(root/"experiments/rgb_model/geometry_rgb.slurm")],check=True)
(root/"plan.json").write_text(json.dumps(plan,indent=2)+"\\n")
job=subprocess.check_output(["sbatch","--parsable","experiments/rgb_model/geometry_rgb.slurm"],cwd=root,text=True).strip()
result={"job_id":job,"remote_root":str(root),"plan":plan,"status":"submitted"}
submission.write_text(json.dumps(result,indent=2)+"\\n")
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    result = json.loads(ssh("~/miniconda3/envs/ai/bin/python -c " + shlex.quote(script)))
    (output / "submission.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
