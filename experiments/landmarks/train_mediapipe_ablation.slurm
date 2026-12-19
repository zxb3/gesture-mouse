#!/usr/bin/env bash
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=mp-action
#SBATCH --output=logs/action-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment directory}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
base="$HOME/dl/final_lab/gesture_mouse_rgb_20261129"
python="$base/.venv/bin/python"
manifest="$base/data/ipn_rgb_ready/clips.jsonl"
cache="$HOME/dl/final_lab/gesture_mouse_landmarks_20261130/data/landmarks"

for seed in 42 43 44; do
  for view in full no-angles shuffled-interior; do
    options=()
    if [[ "$view" != full ]]; then
      options=(--ablation "$view")
    fi
    output="runs/${view}_${seed}"
    if [[ -f "$output/fit.json" ]]; then
      continue
    fi
    if [[ -f "$output/last.pt" ]]; then
      options+=(--resume)
    fi
    printf 'Training %s with seed %s\n' "$view" "$seed"
    "$python" experiments/landmarks/train_landmarks.py --manifest "$manifest" --cache "$cache" \
      --variant temporal --epochs 50 --batch 16 --workers 0 --seed "$seed" \
      --device cuda:0 --output "$output" "${options[@]}"
  done
done
"$python" experiments/landmarks/summarize_mediapipe_ablation.py runs
