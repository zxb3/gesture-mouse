#!/usr/bin/env bash
# Paired crop ablation: same labels, split, network, seed and 50-epoch schedule.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=rgb-hand-crop
#SBATCH --output=logs/crop-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the crop trial snapshot}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
BASE="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
RGB_PY="$BASE/.venv/bin/python"
DETECT_PY="$HOME/dl/final_lab/gesture_mouse/.venv/bin/python"
MANIFEST="$BASE/data/ipn_rgb_ready/clips.jsonl"
FRAMES="$BASE/data/ipn_frames"
WEIGHTS="$HOME/dl/final_lab/gesture_mouse/models/best_416.pt"

if [ ! -f runs/full_temporal_fit.json ]; then
  "$RGB_PY" experiments/rgb_model/diagnose_rgb_fit.py --checkpoint "$BASE/runs/rgb/temporal_seed42/best.pt" \
    --manifest "$MANIFEST" --frames "$FRAMES" --device cuda:0 --output runs/full_temporal_fit.json
fi

"$DETECT_PY" experiments/legacy_pipeline/crop_rgb.py --manifest "$MANIFEST" --frames "$FRAMES" --weights "$WEIGHTS" \
  --output data/hand_crops --splits train val --device cuda:0 --batch 32 --conf 0.25 --scale 1.5 --hold-frames 0

for variant in frame temporal; do
  "$RGB_PY" experiments/legacy_pipeline/train_rgb.py train --manifest "$MANIFEST" --frames data/hand_crops \
    --input-view hand_crop --variant "$variant" --imgsz 160 --epochs 50 --batch 16 \
    --workers 4 --device cuda:0 --output "runs/crop_${variant}_seed42"
  "$RGB_PY" experiments/rgb_model/diagnose_rgb_fit.py --checkpoint "runs/crop_${variant}_seed42/best.pt" \
    --manifest "$MANIFEST" --frames data/hand_crops --device cuda:0 \
    --output "runs/crop_${variant}_fit.json"
done

# This trial only compares train/validation evidence. Test is not evaluated here.
"$RGB_PY" experiments/rgb_model/summarize_crop_trial.py --baseline "$BASE/runs/rgb" --runs runs \
  --cache data/hand_crops --output runs/crop_comparison.json
