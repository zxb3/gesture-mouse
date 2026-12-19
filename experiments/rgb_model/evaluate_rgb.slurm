#!/usr/bin/env bash
# Submit with --dependency=afterok:<train_rgb array job ID>.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=rgb-gesture-test
#SBATCH --output=logs/rgb-test-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from gesture_mouse}"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
python experiments/rgb_model/select_rgb_model.py
for variant in frame mean temporal; do
  python experiments/legacy_pipeline/train_rgb.py evaluate --manifest data/ipn_rgb_ready/clips.jsonl \
    --frames data/ipn_frames --checkpoint "runs/rgb/${variant}_seed42/best.pt" \
    --split test --batch 16 --workers 4 --device cuda:0 \
    --output "runs/rgb/${variant}_test"
done
