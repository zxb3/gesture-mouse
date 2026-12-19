#!/usr/bin/env bash
# Submit only after all original RGB frames have been verified.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=rgb-gesture
#SBATCH --array=0-2%1
#SBATCH --output=logs/rgb-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from gesture_mouse}"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
variants=(frame mean temporal)
variant="${variants[${SLURM_ARRAY_TASK_ID:?Use job array}]}"
python experiments/legacy_pipeline/train_rgb.py train --manifest data/ipn_rgb_ready/clips.jsonl \
  --frames data/ipn_frames --variant "$variant" --imgsz 160 --batch 16 \
  --epochs 50 --workers 4 --device cuda:0 --output "runs/rgb/${variant}_seed42"
