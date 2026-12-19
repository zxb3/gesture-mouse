#!/usr/bin/env bash
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=hand-presence-crop-xl
#SBATCH --output=logs/hand-presence-crop-xl-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the hand-presence experiment directory}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

python="${HAND_KEYPOINT_PYTHON:-$HOME/dl/final_lab/gesture_mouse_rgb_20261129/.venv/bin/python}"
data="${HAND_KEYPOINT_DATA:-data/ipn_pose_expanded_20261201}"
freihand="${HAND_KEYPOINT_FREIHAND:-data/freihand_full_v23}"
negatives="${HAND_KEYPOINT_NEGATIVES:-data/hand_keypoint_negatives/reviewed.json}"
tag="${HAND_KEYPOINT_TAG:-}"
output="${HAND_KEYPOINT_OUTPUT:-runs/hand_presence_crop_xl${tag:+_$tag}_${SLURM_JOB_ID}}"
baseline="${HAND_KEYPOINT_BASELINE:-runs/hand_presence_xl_fullfh_279853/best.pt}"
epochs="${HAND_KEYPOINT_EPOCHS:-12}"
lr="${HAND_KEYPOINT_LR:-0.0015}"
init="${HAND_KEYPOINT_INIT:-}"
extra="${HAND_KEYPOINT_EXTRA:-}"
extra_repeat="${HAND_KEYPOINT_EXTRA_REPEAT:-1}"
select="${HAND_KEYPOINT_SELECT:-$([ -n "$extra" ] && echo target || echo crop)}"
extra_args=""
if [ -n "$extra" ]; then extra_args="--extra-data $extra --extra-repeat $extra_repeat --select-metric $select"; fi

"$python" -c 'import cv2, torch; print(torch.cuda.get_device_name(0), flush=True)'
if [ -n "$init" ]; then
  "$python" experiments/keypoint_variants/train_hand_presence_crop.py --data "$data" --freihand "$freihand" --negatives "$negatives" \
    --output "$output" --baseline-weights "$baseline" --init-weights "$init" \
    --device cuda:0 --epochs "$epochs" --batch 64 --threads 4 --workers 4 \
    --lr "$lr" --sigma-cells 1.5 $extra_args
else
  "$python" experiments/keypoint_variants/train_hand_presence_crop.py --data "$data" --freihand "$freihand" --negatives "$negatives" \
    --output "$output" --baseline-weights "$baseline" \
    --device cuda:0 --epochs "$epochs" --batch 64 --threads 4 --workers 4 \
    --lr "$lr" --sigma-cells 1.5 $extra_args
fi
