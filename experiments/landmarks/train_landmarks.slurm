#!/usr/bin/env bash
# Frozen pretrained landmarks + random gesture classifiers; train/val only.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=landmark-tcn
#SBATCH --output=logs/landmarks-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen landmark snapshot}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
PY="$BASE/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
for variant in mean temporal; do
  "$PY" experiments/landmarks/train_landmarks.py --manifest "$MANIFEST" --cache data/landmarks \
    --variant "$variant" --epochs 50 --batch 16 --workers 0 --seed 42 --device cuda:0 \
    --output "runs/${variant}_seed42"
done
"$PY" experiments/landmarks/summarize_landmark_trial.py \
  --baseline "$HOME/dl/final_lab/gesture_mouse_rgb_geometry_20261130/runs/geometry_temporal_seed42" \
  --runs runs --output runs/landmark_comparison.json
