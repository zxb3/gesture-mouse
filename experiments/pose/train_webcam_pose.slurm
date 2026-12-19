#!/usr/bin/env bash
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --exclude=anode02
#SBATCH --job-name=webcam-pose
#SBATCH --output=logs/pose-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the isolated webcam experiment}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
# Reuse the existing server font so dataset checks do not wait on a download.
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
cp "$HOME/dl/final_lab/gesture_mouse_pose_domain_20261201/.ultralytics/Ultralytics/Arial.ttf" "$YOLO_CONFIG_DIR/Ultralytics/Arial.ttf"
"$HOME/dl/final_lab/gesture_mouse/.venv/bin/python" experiments/pose/train_webcam_pose.py
