#!/usr/bin/env bash
#SBATCH --account=students
#SBATCH --partition=Students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=hand-crop-target
#SBATCH --output=/home/stu/dl/gesture_mouse_vm24/logs/hand-crop-target-%j.log

set -euo pipefail
cd /home/stu/dl/gesture_mouse_vm24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

python="/home/stu/dl/gesture_mouse_vm24/.venv/bin/python"
init="${HAND_KEYPOINT_INIT:-runs/hand_presence_crop_xl_continue_283759/best.pt}"
baseline="${HAND_KEYPOINT_BASELINE:-$init}"
extra="${HAND_KEYPOINT_EXTRA:-data/hand_keypoint_target_rounds}"
extra_repeat="${HAND_KEYPOINT_EXTRA_REPEAT:-8}"
select="${HAND_KEYPOINT_SELECT:-target}"
lr="${HAND_KEYPOINT_LR:-0.0003}"
epochs="${HAND_KEYPOINT_EPOCHS:-8}"
tag="${HAND_KEYPOINT_TAG:-target}"
output="${HAND_KEYPOINT_OUTPUT:-runs/hand_presence_crop_xl${tag:+_$tag}_${SLURM_JOB_ID}}"
extra_args=""
if [ -n "$extra" ]; then extra_args="--extra-data $extra --extra-repeat $extra_repeat --select-metric $select"; fi

"$python" -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_available(), flush=True)'
"$python" experiments/keypoint_variants/train_hand_presence_crop.py \
  --data data/ipn_pose_expanded_20261201 \
  --freihand data/freihand_pose \
  --negatives data/hand_keypoint_negatives/reviewed.json \
  --init-weights "$init" --baseline-weights "$baseline" --output "$output" \
  --device cuda:0 --epochs "$epochs" --batch 64 --threads 4 --workers 4 \
  --lr "$lr" --sigma-cells 1.5 $extra_args
