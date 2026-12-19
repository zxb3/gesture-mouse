#!/usr/bin/env bash
# Submit with --dependency=afterok:<training-array-id> after scripts/train.slurm.
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=anode02
#SBATCH --job-name=gesture-test
#SBATCH --output=logs/evaluate-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
export YOLO_OFFLINE=true
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
python experiments/server/select_model.py --project runs/gesture_mouse
for size in 416 320; do
    IMGSZ="$size" RUN_NAME="yolo11n_${size}" bash scripts/server_pipeline.sh evaluate
done
echo "EXPERIMENTS_COMPLETE"
