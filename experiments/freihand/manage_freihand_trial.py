"""Freeze, prepare, submit, observe and retrieve the isolated FreiHAND experiment."""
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

from ipn_data import sha256

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/ipn/freihand_trial"
REMOTE = "dl/final_lab/gesture_mouse_freihand_20261201"
FILES = ("experiments/legacy_pipeline/fetch_freihand.py", "experiments/legacy_pipeline/prepare_freihand_trial.py", "experiments/legacy_pipeline/train_freihand_pose.py", "experiments/freihand/summarize_freihand_trial.py",
         "experiments/freihand/train_freihand.slurm", "experiments/legacy_pipeline/extract_yolo_pose.py", "experiments/legacy_pipeline/yolo_pose_features.py", "experiments/legacy_pipeline/landmark_features.py",
         "experiments/legacy_pipeline/landmark_model.py", "experiments/landmarks/train_landmarks.py", "experiments/legacy_pipeline/train_rgb.py", "experiments/legacy_pipeline/rgb_model.py", "experiments/legacy_pipeline/ipn_data.py", "experiments/legacy_pipeline/crop_rgb.py")


def ssh(code):
    result = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "107-ustc",
        "~/miniconda3/envs/ai/bin/python -c " + shlex.quote(code)], text=True, timeout=60)
    return json.loads(result)


def freeze():
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "output/freihand_trial_source.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        for name in FILES:package.add(ROOT / name, arcname=name)
    plan = {"date": "2026-12-01", "experiment": "independent FreiHAND supervision before matched IPN pose adaptation",
            "freihand_train_base_samples": 8192, "freihand_val_official_evaluation_samples": 1024,
            "versions_per_training_base_sample": 1, "public_replay_images": 2048,
            "freihand_pose_epochs": 15, "domain_pose_epochs": 15, "pose_lr": .0002, "pose_imgsz": 640,
            "pose_batch": 32, "action_epochs": 50, "action_seed": 42, "action_parameters": 176910,
            "primary_metric": "same 725-clip IPN development validation macro-F1; report G01/G02 precision/recall/F1",
            "initial_pose_sha256": "090a45aa7401cf62957b218926afb0c06329d86f950504d22106703acd90a8e6",
            "previous_domain_pose_sha256": "cf5880a06974bf7269a8955f72c613cd156b7226af5e70edcdc19b4204264825",
            "original_ipn_manifest_sha256": "73f9018894b4504dd762e855400ca6d0f19c6198e15f61bdcb87ce742c1fe2eb",
            "expanded_23040_ipn_dataset_used": False, "ipn_outer_validation_used_for_pose_training_or_selection": False,
            "ipn_test_opened": False, "official_freihand_evaluation_subset_used_as_pose_validation": True,
            "person_disjoint_freihand_claimed": False, "no_mouse_input": True,
            "source_sha256": {name: sha256(ROOT / name) for name in FILES}, "archive_sha256": sha256(archive)}
    for path, name in ((archive, "source.tar.gz"),):
        subprocess.run(["scp", str(path), f"107-ustc:{REMOTE}/{name}"], check=True)
    (ARTIFACT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    subprocess.run(["scp", str(ARTIFACT / "plan.json"), f"107-ustc:{REMOTE}/plan_upload.json"], check=True)
    code = '''from pathlib import Path
import hashlib,json,tarfile,py_compile
r=Path.home()/REMOTE
plan=json.loads((r/'plan_upload.json').read_text())
if (r/'submission.json').exists():raise ValueError('Frozen submitted trial cannot be overwritten')
assert hashlib.sha256((r/'source.tar.gz').read_bytes()).hexdigest()==plan['archive_sha256']
with tarfile.open(r/'source.tar.gz') as package:
 for member in package.getmembers():assert member.isfile() and r.resolve() in (r/member.name).resolve().parents
 package.extractall(r)
for name,wanted in plan['source_sha256'].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted,name
 if name.endswith('.py'):py_compile.compile(str(r/name),doraise=True)
base=r.parent/'gesture_mouse_rgb_20261129'
prev=r.parent/'gesture_mouse_yolopose_20261130'
domain=r.parent/'gesture_mouse_pose_domain_20261201'
assert hashlib.sha256((base/'data/ipn_rgb_ready/clips.jsonl').read_bytes()).hexdigest()==plan['original_ipn_manifest_sha256']
initial=prev/'runs/pose_hand_seed42/weights/best.pt'
assert hashlib.sha256(initial.read_bytes()).hexdigest()==plan['initial_pose_sha256']
(r/'downloads').mkdir(exist_ok=True)
import shutil
shutil.copyfile(initial,r/'downloads/initial_pose.pt')
(r/'data/domain').mkdir(parents=True,exist_ok=True)
shutil.copyfile(domain/'data/domain/domain_audit.json',r/'data/domain/domain_audit.json')
(r/'plan.json').write_text(json.dumps(plan,indent=2)+'\\n')
print(json.dumps({'status':'frozen','sources':len(plan['source_sha256'])}))
'''.replace("REMOTE", repr(REMOTE))
    return ssh(code)


def prepare():
    code = '''from pathlib import Path
import json,subprocess,sys
r=Path.home()/REMOTE
if not (r/'data/freihand_archives/completed.json').exists():
 print(json.dumps({'status':'download_pending'}));raise SystemExit
if (r/'data/freihand_pose/dataset_audit.json').exists():
 print(json.dumps({'status':'data_prepared'}));raise SystemExit
p=r/'prepare_launch.json'
if p.exists(): print(p.read_text());raise SystemExit
py=r.parent/'gesture_mouse/.venv/bin/python'
replay=r.parent/'gesture_mouse_pose_domain_20261201/data/domain/lists/train.txt'
with (r/'logs/prepare.log').open('ab') as log:
 process=subprocess.Popen([str(py),'experiments/legacy_pipeline/prepare_freihand_trial.py','--replay-list',str(replay)],cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={'status':'preparing','pid':process.pid,'remote_root':str(r)}
p.write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    return ssh(code)


def submit():
    code = '''from pathlib import Path
import hashlib,json,subprocess
r=Path.home()/REMOTE
if (r/'submission.json').exists():print((r/'submission.json').read_text());raise SystemExit
data=json.loads((r/'data/freihand_pose/dataset_audit.json').read_text())
assert data['status']=='complete' and data['freihand_counts']=={'train':8192,'val':1024}
plan=json.loads((r/'plan.json').read_text())
for name,wanted in plan['source_sha256'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted,name
subprocess.run(['bash','-n','experiments/freihand/train_freihand.slurm'],cwd=r,check=True)
job=subprocess.check_output(['sbatch','--parsable','experiments/freihand/train_freihand.slurm'],cwd=r,text=True).strip()
result={'status':'submitted','job_id':job,'remote_root':str(r),'data_counts':data['freihand_counts']}
(r/'submission.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''.replace("REMOTE", repr(REMOTE))
    result = ssh(code)
    (ARTIFACT / "submission.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def status():
    code = '''from pathlib import Path
import csv,json,subprocess
r=Path.home()/REMOTE
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,ValueError):return None
out={'downloads':read(r/'data/freihand_archives/status.json'),'downloads_complete':(r/'data/freihand_archives/completed.json').exists(),
 'dataset':read(r/'data/freihand_pose/dataset_audit.json'),'comparison_ready':(r/'runs/freihand_comparison.json').exists()}
submission=read(r/'submission.json')
if submission:
 job=submission['job_id'];q=subprocess.run(['squeue','--noheader','-j',job,'-o','%T'],capture_output=True,text=True)
 out.update(job_id=job,queue_state=q.stdout.strip())
for name in ('pose_freihand','pose_domain'):
 p=r/('runs/'+name+'/results.csv')
 rows=list(csv.DictReader(p.open())) if p.exists() else []
 out[name]={'epochs':len(rows),'latest':rows[-1] if rows else None}
for cache in ('ipn_fh_only','ipn_yolo_2d'):out[cache]=read(r/('data/'+cache+'/landmark_manifest.json'))
for name in ('fh_only_tcn','yolo_2d_tcn'):
 p=r/('runs/'+name+'/history.jsonl')
 out[name]={'epochs':len(p.read_text().splitlines())} if p.exists() else {'epochs':0}
logs=list((r/'logs').glob('*.log'))
if logs:
 p=max(logs,key=lambda p:p.stat().st_mtime)
 with p.open('rb') as stream:
  stream.seek(max(0,p.stat().st_size-1800));tail=stream.read().decode(errors='replace')
 out['latest_log']=p.name;out['log_tail']=tail.splitlines()[-2:]
print(json.dumps(out))
'''.replace("REMOTE", repr(REMOTE))
    result = ssh(code);result["observed_utc"] = datetime.now(timezone.utc).isoformat()
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    (ARTIFACT / "status.json").write_text(json.dumps(result, indent=2) + "\n")
    # Keep routine status compact; complete metadata is saved locally.
    return {key: value for key, value in result.items() if key not in ("dataset", "ipn_fh_only", "ipn_yolo_2d")}


def collect():
    code = '''from pathlib import Path
import hashlib,json,tarfile
r=Path.home()/REMOTE
comparison=json.loads((r/'runs/freihand_comparison.json').read_text())
files=['plan.json','submission.json','data/freihand_pose/dataset_audit.json','data/freihand_pose/samples.jsonl',
 'data/freihand_pose/replay_samples.jsonl','data/domain/domain_audit.json','runs/freihand_comparison.json',
 'runs/pose_freihand_result.json','runs/pose_domain_result.json','runs/freihand_after_domain.json']
for name in ('pose_freihand','pose_domain'):
 files += ['runs/'+name+'/'+f for f in ('results.csv','args.yaml','weights/best.pt')]
for name in ('fh_only_tcn','yolo_2d_tcn'):
 files += ['runs/'+name+'/'+f for f in ('config.json','history.jsonl','best_validation.json','fit.json','best.pt')]
for name in ('ipn_fh_only','ipn_yolo_2d'):files.append('data/'+name+'/landmark_manifest.json')
for name in ('FreiHAND_pub_v2.zip.source.json','FreiHAND_pub_v2_eval.zip.source.json'):files.append('data/freihand_archives/'+name)
files += [str(p.relative_to(r)) for p in (r/'logs').glob('*.log')]
for name in ('reference_submission.json','independent_val_overlap_audit.json','startup_fix.json',
             'submission_before_font_fix.json','runs/freihand_prior_domain.json'):
 if (r/name).exists():files.append(name)
plan=json.loads((r/'plan.json').read_text())
archive=r/'freihand_results.tar.gz'
with tarfile.open(archive,'w:gz') as package:
 for name in files:package.add(r/name,arcname=name)
 for name,wanted in plan['source_sha256'].items():
  assert hashlib.sha256((r/name).read_bytes()).hexdigest()==wanted,name
  package.add(r/name,arcname='source/'+name)
 if (r/'reference_submission.json').exists():
  reference=json.loads((r/'reference_submission.json').read_text())
  p=r/'experiments/legacy_pipeline/evaluate_freihand_reference.py'
  assert hashlib.sha256(p.read_bytes()).hexdigest()==reference['source_sha256']
  package.add(p,arcname='source/evaluate_freihand_reference.py')
print(json.dumps({'archive':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'comparison':comparison}))
'''.replace("REMOTE", repr(REMOTE))
    result = ssh(code)
    archive = ROOT / "output/freihand_results.tar.gz"
    subprocess.run(["scp", f"107-ustc:{result['archive']}", str(archive)], check=True)
    if sha256(archive) != result["sha256"]:raise ValueError("Result archive checksum mismatch")
    with tarfile.open(archive) as package:
        for member in package.getmembers():
            if not member.isfile() or ARTIFACT.resolve() not in (ARTIFACT / member.name).resolve().parents:raise ValueError("Unsafe result member")
        package.extractall(ARTIFACT, filter="data")
    for stage in ("pose_freihand", "pose_domain"):
        pose = ARTIFACT / "runs" / stage / "weights/best.pt"
        report = json.loads((ARTIFACT / "runs" / (stage + "_result.json")).read_text())
        if sha256(pose) != report["checkpoint_sha256"]:raise ValueError("Pose checkpoint changed")
    result["status"] = "complete_and_verified"
    (ARTIFACT / "completed_results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "prepare", "submit", "status", "collect"))
    args = parser.parse_args()
    print(json.dumps(globals()[args.mode]()), flush=True)
