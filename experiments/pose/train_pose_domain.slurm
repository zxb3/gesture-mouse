#!/usr/bin/env bash
# Training-domain-only pseudo labels; unchanged 725-clip action validation.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=pose-domain
#SBATCH --output=logs/domain-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen domain snapshot}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
PREV="$HOME/dl/final_lab/gesture_mouse_yolopose_20261130"
POSE_PY="$HOME/dl/final_lab/gesture_mouse/.venv/bin/python"
RGB_PY="$BASE/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
"$POSE_PY" experiments/pose/prepare_pose_domain.py --manifest "$MANIFEST" --cache "$PREV/data/ipn_mp_2d" \
  --frames "$BASE/data/ipn_frames" --public-list "$PREV/data/hand_pose/lists/train.txt" --output data/domain
"$POSE_PY" experiments/pose/finetune_pose_domain.py --data data/domain/hand_pose.yaml --weights "$PREV/runs/pose_hand_seed42/weights/best.pt"
"$POSE_PY" experiments/legacy_pipeline/extract_yolo_pose.py --manifest "$MANIFEST" --frames "$BASE/data/ipn_frames" \
  --weights runs/pose_domain/weights/best.pt --output data/ipn_yolo_2d --imgsz 640 --batch 32 --device cuda:0
"$RGB_PY" experiments/landmarks/train_landmarks.py --manifest "$MANIFEST" --cache data/ipn_yolo_2d \
  --variant temporal --epochs 50 --batch 16 --workers 0 --seed 42 --device cuda:0 --output runs/yolo_2d_tcn
"$RGB_PY" experiments/pose/summarize_pose_domain.py --previous "$PREV/runs/yolo_pose_comparison.json" \
  --run runs/yolo_2d_tcn --pose-result runs/pose_result.json --output runs/domain_comparison.json
