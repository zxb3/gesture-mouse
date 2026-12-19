#!/usr/bin/env bash
# Paired geometry ablation; reuse the frozen v2 crop cache, train/val only.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=rgb-box-motion
#SBATCH --output=logs/geometry-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the geometry trial snapshot}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
CROP="$HOME/dl/final_lab/gesture_mouse_rgb_crop_v2_20261129"
RGB_PY="$BASE/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
FRAMES="$CROP/data/hand_crops"

"$RGB_PY" experiments/legacy_pipeline/train_rgb.py train --manifest "$MANIFEST" --frames "$FRAMES" \
  --input-view hand_crop --geometry --variant temporal --imgsz 160 --epochs 50 \
  --batch 16 --workers 4 --device cuda:0 --seed 42 --output runs/geometry_temporal_seed42
"$RGB_PY" experiments/rgb_model/diagnose_rgb_fit.py --checkpoint runs/geometry_temporal_seed42/best.pt \
  --manifest "$MANIFEST" --frames "$FRAMES" --device cuda:0 --output runs/geometry_fit.json
"$RGB_PY" experiments/rgb_model/summarize_geometry_trial.py --baseline "$CROP/runs/crop_temporal_seed42" \
  --run runs/geometry_temporal_seed42 --output runs/geometry_comparison.json
