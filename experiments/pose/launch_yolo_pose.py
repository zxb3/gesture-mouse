"""Freeze and submit the hand-pose fine-tuning and matched action experiment."""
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
REMOTE = "dl/final_lab/gesture_mouse_yolopose_20261130"
FILES = ("experiments/pose/prepare_hand_pose.py", "experiments/pose/finetune_yolo_pose.py", "experiments/legacy_pipeline/yolo_pose_features.py", "experiments/legacy_pipeline/extract_yolo_pose.py",
         "experiments/pose/summarize_yolo_pose.py", "experiments/pose/train_yolo_pose.slurm", "experiments/legacy_pipeline/landmark_features.py", "experiments/legacy_pipeline/landmark_model.py",
         "experiments/landmarks/train_landmarks.py", "experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/ipn_data.py", "experiments/legacy_pipeline/crop_rgb.py",
         "tests/test_yolo_pose.py", "experiments/pose/build_2d_landmark_cache.py")


def ssh_python(script):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(script)], text=True)


def main():
    output = ROOT / "artifacts/ipn/yolo_pose_trial";output.mkdir(parents=True, exist_ok=True)
    if (output / "submission.json").exists():print((output / "submission.json").read_text());return
    cache = ROOT / "data/ipn_landmarks_2d_20261130"
    metadata = json.loads((cache / "landmark_manifest.json").read_text())
    assert sha256(cache / "landmarks.npz") == metadata["data_sha256"]
    archive = ROOT / "output/yolo_pose_source_20261130.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        for name in FILES:package.add(ROOT / name, arcname=name)
        for name in ("landmarks.npz", "landmark_manifest.json"):
            package.add(cache / name, arcname="data/ipn_mp_2d/" + name)
    plan = {"experiment": "fine-tuned YOLO11n-Pose plus random XY-only TCN; matched MediaPipe XY reference",
            "date": "2026-11-30", "pose_epochs": 50, "imgsz": 640, "pose_batch": 32,
            "tcn_epochs": 50, "tcn_batch": 16, "seed": 42, "test_opened": False,
            "pose_dataset_url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip",
            "pose_dataset_sha256": "8f383934dd6f63b04795f2b055151ba10552709c45adf043d47eea05d9cbf99f",
            "initial_weights_url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
            "initial_weights_sha256": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
            "action_manifest_sha256": metadata["pipeline"]["manifest_sha256"],
            "mp_2d_cache": metadata, "archive_sha256": sha256(archive),
            "source_sha256": {name: sha256(ROOT / name) for name in FILES}}
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for local, name in ((archive, "source_upload.tar.gz"), (output / "plan.json", "plan_upload.json")):
        subprocess.run(["scp", "-o", "BatchMode=yes", str(local), f"107-ustc:{REMOTE}/{name}"], check=True)
    script = '''import pathlib,json,hashlib,subprocess,tarfile,py_compile
root=pathlib.Path.home()/REMOTE
if (root/"submission.json").exists():
 print((root/"submission.json").read_text());raise SystemExit
plan=json.loads((root/"plan_upload.json").read_text())
archive=root/"source_upload.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest()==plan["archive_sha256"]
if (root/"plan.json").exists():assert json.loads((root/"plan.json").read_text())==plan
for filename,key in (("hand-keypoints.zip","pose_dataset_sha256"),("yolo11n-pose.pt","initial_weights_sha256")):
 final=root/"downloads"/filename
 source=final if final.exists() else final.with_suffix(final.suffix+".partial")
 assert hashlib.sha256(source.read_bytes()).hexdigest()==plan[key],filename
 if source!=final:source.rename(final)
with tarfile.open(archive) as package:
 for member in package.getmembers():
  assert member.isfile() and root.resolve() in (root/member.name).resolve().parents
 package.extractall(root)
for name,wanted in plan["source_sha256"].items():
 path=root/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==wanted,name
 if path.suffix==".py":py_compile.compile(str(path),doraise=True)
cache=root/"data/ipn_mp_2d/landmarks.npz"
assert hashlib.sha256(cache.read_bytes()).hexdigest()==plan["mp_2d_cache"]["data_sha256"]
env=root.parent/"gesture_mouse/.venv/bin/python"
if not (root/"data/hand_pose/dataset_audit.json").exists():
 subprocess.run([str(env),"experiments/pose/prepare_hand_pose.py","--archive","downloads/hand-keypoints.zip","--output","data/hand_pose"],cwd=root,check=True)
(root/"plan.json").write_text(json.dumps(plan,indent=2)+"\\n")
subprocess.run(["bash","-n","experiments/pose/train_yolo_pose.slurm"],cwd=root,check=True)
job=subprocess.check_output(["sbatch","--parsable","experiments/pose/train_yolo_pose.slurm"],cwd=root,text=True).strip()
result={"job_id":job,"remote_root":str(root),"status":"submitted","plan":plan}
(root/"submission.json").write_text(json.dumps(result,indent=2)+"\\n")
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    response = ssh_python(script)
    # Dataset preparation emits one JSON progress line before the submission record.
    result = json.loads(response.strip().splitlines()[-1])
    (output / "submission.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"job_id": result["job_id"], "status": "submitted", "source_archive_bytes": archive.stat().st_size}), flush=True)


if __name__ == "__main__":main()
