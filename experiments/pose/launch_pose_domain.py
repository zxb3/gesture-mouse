"""Freeze and submit training-domain-only pose adaptation, without new frame uploads."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import json
from pathlib import Path
import shlex
import subprocess
import tarfile

from ipn_data import sha256

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "dl/final_lab/gesture_mouse_pose_domain_20261201"
FILES = ("experiments/pose/prepare_pose_domain.py", "experiments/pose/finetune_pose_domain.py", "experiments/pose/summarize_pose_domain.py", "experiments/pose/train_pose_domain.slurm",
         "experiments/legacy_pipeline/extract_yolo_pose.py", "experiments/legacy_pipeline/yolo_pose_features.py", "experiments/legacy_pipeline/landmark_features.py", "experiments/legacy_pipeline/landmark_model.py",
         "experiments/landmarks/train_landmarks.py", "experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/ipn_data.py", "experiments/legacy_pipeline/crop_rgb.py")


def main():
    output = ROOT / "artifacts/ipn/pose_domain_trial";output.mkdir(parents=True, exist_ok=True)
    if (output / "submission.json").exists():print((output / "submission.json").read_text());return
    archive = ROOT / "output/pose_domain_source.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        for name in FILES:package.add(ROOT / name, arcname=name)
    plan = {"experiment": "IPN TRAIN-only pose adaptation with fixed public replay",
            "date": "2026-12-01", "pose_epochs": 15, "pose_learning_rate": .0002, "imgsz": 640,
            "pose_batch": 32, "action_epochs": 50, "action_batch": 16, "seed": 42,
            "primary_metric": "outer action validation macro-F1", "test_opened": False,
            "original_action_validation_used_for_pose_fit": False,
            "sampling": "first/middle/last per original TRAIN clip, hash caps 256/64 per class; 24/6 inner groups; 2048 public replay",
            "initial_pose_sha256": "090a45aa7401cf62957b218926afb0c06329d86f950504d22106703acd90a8e6",
            "teacher_cache_sha256": "a6aebb2a892f0d22769c8bd85b4eb1d834dd07128c3626c241e0473f3598415c",
            "source_sha256": {name: sha256(ROOT / name) for name in FILES}, "archive_sha256": sha256(archive)}
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    def ssh(code):return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)], text=True)
    ssh("from pathlib import Path\nr=Path.home()/" + repr(REMOTE) + "\n(r/'logs').mkdir(parents=True,exist_ok=True)")
    for path, name in ((archive, "source.tar.gz"), (output / "plan.json", "plan_upload.json")):
        subprocess.run(["scp", str(path), f"107-ustc:{REMOTE}/{name}"], check=True)
    code = '''from pathlib import Path
import json,hashlib,tarfile,subprocess,py_compile
r=Path.home()/REMOTE
if (r/"submission.json").exists():
 print((r/"submission.json").read_text());raise SystemExit
plan=json.loads((r/"plan_upload.json").read_text())
archive=r/"source.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest()==plan["archive_sha256"]
with tarfile.open(archive) as package:
 for member in package.getmembers():assert member.isfile() and r.resolve() in (r/member.name).resolve().parents
 package.extractall(r)
for name,wanted in plan["source_sha256"].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted,name
 if name.endswith(".py"):py_compile.compile(str(r/name),doraise=True)
prev=r.parent/"gesture_mouse_yolopose_20261130"
assert hashlib.sha256((prev/"runs/pose_hand_seed42/weights/best.pt").read_bytes()).hexdigest()==plan["initial_pose_sha256"]
assert hashlib.sha256((prev/"data/ipn_mp_2d/landmarks.npz").read_bytes()).hexdigest()==plan["teacher_cache_sha256"]
(r/"plan.json").write_text(json.dumps(plan,indent=2)+"\\n")
subprocess.run(["bash","-n","experiments/pose/train_pose_domain.slurm"],cwd=r,check=True)
job=subprocess.check_output(["sbatch","--parsable","experiments/pose/train_pose_domain.slurm"],cwd=r,text=True).strip()
result={"job_id":job,"remote_root":str(r),"status":"submitted","plan":plan}
(r/"submission.json").write_text(json.dumps(result,indent=2)+"\\n")
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    result = json.loads(ssh(code))
    (output / "submission.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"job_id": result["job_id"], "status": "submitted"}), flush=True)


if __name__ == "__main__":main()
