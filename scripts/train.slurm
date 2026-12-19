#!/usr/bin/env bash
# Submit from the project directory: sbatch scripts/train.slurm
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=gesture-compare
#SBATCH --array=0-1
#SBATCH --output=logs/train-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from gesture_mouse}"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
export YOLO_OFFLINE=true
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
test -f data/gesture_yolo/dataset.yaml
bash scripts/server_pipeline.sh preflight
python -m pip freeze > "logs/packages-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"
sizes=(416 320)
size="${sizes[${SLURM_ARRAY_TASK_ID:?Use the two-element job array}]}"
IMGSZ="$size" RUN_NAME="yolo11n_${size}" bash scripts/server_pipeline.sh train
python experiments/server/train.py evaluate --data data/gesture_yolo/dataset.yaml \
    --model "runs/gesture_mouse/yolo11n_${size}/weights/best.pt" \
    --device 0 --imgsz "$size" --split val --name "yolo11n_${size}_val"
echo "TRAIN_AND_VALIDATION_COMPLETE size=$size"
