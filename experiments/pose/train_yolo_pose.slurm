#!/usr/bin/env bash
# Transfer body-pose weights to hand pose, then retrain a matched XY-only TCN.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=yolo-hand-pose
#SBATCH --output=logs/yolopose-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from frozen YOLO-Pose trial}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
POSE_PY="$HOME/dl/final_lab/gesture_mouse/.venv/bin/python"
RGB_PY="$BASE/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
if [ ! -f runs/pose_result.json ]; then
  if [ -f runs/pose_hand_seed42/weights/last.pt ]; then
    "$POSE_PY" experiments/pose/finetune_yolo_pose.py --data data/hand_pose/hand_pose.yaml --weights downloads/yolo11n-pose.pt --resume
  else
    "$POSE_PY" experiments/pose/finetune_yolo_pose.py --data data/hand_pose/hand_pose.yaml --weights downloads/yolo11n-pose.pt
  fi
fi
"$POSE_PY" experiments/legacy_pipeline/extract_yolo_pose.py --manifest "$MANIFEST" --frames "$BASE/data/ipn_frames" \
  --weights runs/pose_hand_seed42/weights/best.pt --output data/ipn_yolo_2d --imgsz 640 --batch 32 --device cuda:0
"$RGB_PY" experiments/landmarks/train_landmarks.py --manifest "$MANIFEST" --cache data/ipn_mp_2d \
  --variant temporal --epochs 50 --batch 16 --workers 0 --seed 42 --device cuda:0 --output runs/mp_2d_tcn
"$RGB_PY" experiments/landmarks/train_landmarks.py --manifest "$MANIFEST" --cache data/ipn_yolo_2d \
  --variant temporal --epochs 50 --batch 16 --workers 0 --seed 42 --device cuda:0 --output runs/yolo_2d_tcn
"$RGB_PY" experiments/pose/summarize_yolo_pose.py \
  --baseline "$HOME/dl/final_lab/gesture_mouse_landmarks_20261130/runs/temporal_seed42" \
  --runs runs --output runs/yolo_pose_comparison.json
