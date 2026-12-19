"""Package a reviewed local snapshot pilot and submit one bounded pose-only GPU job."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

import cv2
import numpy as np

from prepare_pose_domain import hand_label


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def launch(args):
    root = Path(__file__).resolve().parents[2]
    output = args.audit / "training"
    if (output / "submission.json").exists():
        print((output / "submission.json").read_text());return
    output.mkdir(parents=True, exist_ok=True)
    source_rows = json.loads((args.audit / "samples.json").read_text())
    if len(source_rows) != 16:raise ValueError("The reviewed block split is frozen for these 16 snapshots")
    # Whole visually reviewed pose/location blocks stay together. No random frame split.
    groups = [0,0,1,1,1,2,2,2,3,3,3,4,4,5,5,5]
    val_groups = {3,4}
    package = output / "source"
    images, labels = package / "data/images/webcam", package / "data/labels/webcam"
    images.mkdir(parents=True, exist_ok=True);labels.mkdir(parents=True, exist_ok=True)
    records = []
    for row, group in zip(source_rows, groups):
        path = Path(row["image"])
        if digest(path) != row["image_sha256"] or row["reference"] is None:raise ValueError("Raw image/reference changed")
        image = cv2.imread(str(path));h,w = image.shape[:2]
        points = np.zeros((21,3), np.float64)
        points[:,:2] = np.asarray(row["reference"]) / [w,h]
        label = hand_label(points, 1)
        if label is None:raise ValueError("Invalid reference hand")
        shutil.copyfile(path, images / path.name)
        (labels / path.with_suffix(".txt").name).write_text(label + "\n")
        records.append({"name":path.name,"image_sha256":row["image_sha256"],"reference":row["reference"],
                        "group":group,"split":"val" if group in val_groups else "train"})
    (package / "data/samples.json").write_text(json.dumps(records,indent=2))
    for name in ("experiments/pose/train_webcam_pose.py","experiments/pose/train_webcam_pose.slurm"):
        shutil.copyfile(root / name, package / name)
    shutil.copyfile(root / "models/yolo_pose_domain/pose.pt", package / "initial_pose.pt")
    plan = {"experiment":"personal webcam pose adaptation with fixed replay", "initial_pose_sha256":digest(package/"initial_pose.pt"),
            "source_sha256":{name:digest(package/name) for name in ("experiments/pose/train_webcam_pose.py","experiments/pose/train_webcam_pose.slurm")},
            "webcam_train":11,"webcam_val":5,"validation_groups":sorted(val_groups),"epochs":20,"freeze":10,
            "label_type":"offline teacher predictions; not manually corrected joint truth","action_classifier_retraining":False,
            "test_opened":False,"system_input_sent":False}
    (package / "plan.json").write_text(json.dumps(plan,indent=2))
    archive = output / "source.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for path in sorted(package.rglob("*")):
            if path.is_file():tar.add(path,arcname=path.relative_to(package))
    if args.prepare_only:
        print(json.dumps({"status":"prepared","archive":str(archive),"plan":plan}),flush=True)
        return
    remote = "dl/final_lab/gesture_mouse_webcam_pose_20261205"
    def ssh(code):
        return subprocess.check_output(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","107-ustc",
                "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)],text=True)
    ssh("from pathlib import Path; p=Path.home()/"+repr(remote)+"; p.mkdir(exist_ok=False); (p/'logs').mkdir()")
    subprocess.run(["scp",str(archive),f"107-ustc:{remote}/source.tar.gz"],check=True)
    code = '''from pathlib import Path
import hashlib,json,tarfile,subprocess,py_compile
r=Path.home()/REMOTE
archive=r/'source.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
with tarfile.open(archive) as tar:
 for m in tar.getmembers():assert m.isfile() and r.resolve() in (r/m.name).resolve().parents
 tar.extractall(r)
plan=json.loads((r/'plan.json').read_text())
for name,wanted in plan['source_sha256'].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted
 if name.endswith('.py'):py_compile.compile(str(r/name),doraise=True)
subprocess.run(['bash','-n','experiments/pose/train_webcam_pose.slurm'],cwd=r,check=True)
job=subprocess.check_output(['sbatch','--parsable','experiments/pose/train_webcam_pose.slurm'],cwd=r,text=True).strip()
report={'job_id':job,'remote_root':str(r),'status':'submitted','plan':plan}
(r/'submission.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
'''.replace("REMOTE",repr(remote)).replace("ARCHIVE_SHA",repr(digest(archive)))
    report=json.loads(ssh(code))
    (output/"submission.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--prepare-only",action="store_true")
    launch(p.parse_args())
