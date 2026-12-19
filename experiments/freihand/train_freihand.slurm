#!/usr/bin/env bash
# Independent supervision pilot; no new IPN test evaluation.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=freihand-pose
#SBATCH --output=logs/freihand-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen FreiHAND trial}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
DOMAIN="$HOME/dl/final_lab/gesture_mouse_pose_domain_20261201"
POSE_PY="$HOME/dl/final_lab/gesture_mouse/.venv/bin/python"
RGB_PY="$BASE/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
"$POSE_PY" experiments/legacy_pipeline/train_freihand_pose.py --data data/freihand_pose/hand_pose.yaml --weights downloads/initial_pose.pt \
  --stage freihand --output runs/pose_freihand
"$POSE_PY" experiments/legacy_pipeline/train_freihand_pose.py --data "$DOMAIN/data/domain/hand_pose.yaml" --weights runs/pose_freihand/weights/best.pt \
  --stage domain --output runs/pose_domain
"$POSE_PY" -c 'import json;from ultralytics import YOLO;from train_freihand_pose import metric_row;from fetch_freihand import atomic_json;from pathlib import Path; m=YOLO("runs/pose_domain/weights/best.pt",task="pose").val(data=str(Path("data/freihand_pose/hand_pose.yaml").resolve()),imgsz=640,batch=32,workers=4,device=0,plots=False);atomic_json(Path("runs/freihand_after_domain.json"),metric_row(m))'
for stage in freihand domain; do
  if [ "$stage" = freihand ]; then CACHE="data/ipn_fh_only"; ACTION="runs/fh_only_tcn"; else CACHE="data/ipn_yolo_2d"; ACTION="runs/yolo_2d_tcn"; fi
  "$POSE_PY" experiments/legacy_pipeline/extract_yolo_pose.py --manifest "$MANIFEST" --frames "$BASE/data/ipn_frames" \
    --weights "runs/pose_${stage}/weights/best.pt" --output "$CACHE" --imgsz 640 --batch 32 --device cuda:0
  "$RGB_PY" experiments/landmarks/train_landmarks.py --manifest "$MANIFEST" --cache "$CACHE" \
    --variant temporal --epochs 50 --batch 16 --workers 0 --seed 42 --device cuda:0 --output "$ACTION"
done
"$POSE_PY" experiments/freihand/summarize_freihand_trial.py --previous "$DOMAIN/runs/domain_comparison.json" --runs runs
