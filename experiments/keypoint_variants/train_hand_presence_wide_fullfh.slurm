#!/usr/bin/env bash
#SBATCH --account=competition
#SBATCH --partition=P107-RTX5090
#SBATCH --qos=qos_p107-rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --exclude=anode02
#SBATCH --job-name=hand-presence-wide-full
#SBATCH --output=logs/hand-presence-wide-full-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the hand-presence experiment directory}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

python="${HAND_KEYPOINT_PYTHON:-$HOME/dl/final_lab/gesture_mouse_rgb_20261129/.venv/bin/python}"
data="${HAND_KEYPOINT_DATA:-data/ipn_pose_expanded_20261201}"
freihand="${HAND_KEYPOINT_FREIHAND:-data/freihand_full_v23}"
negatives="${HAND_KEYPOINT_NEGATIVES:-data/hand_keypoint_negatives/reviewed.json}"
output="${HAND_KEYPOINT_OUTPUT:-runs/hand_presence_wide_fullfh_${SLURM_JOB_ID}}"
epochs="${HAND_KEYPOINT_EPOCHS:-8}"
lr="${HAND_KEYPOINT_LR:-0.0003}"
init="${HAND_KEYPOINT_INIT:-runs/hand_presence_wide_continue_23135_8ep_23164_vm24.pt}"

"$python" -c 'import cv2, torch; print(torch.cuda.get_device_name(0), flush=True)'
if [ -n "$init" ]; then
  "$python" experiments/keypoint_variants/train_hand_presence_wide.py --data "$data" --freihand "$freihand" --negatives "$negatives" \
    --output "$output" --device cuda:0 --epochs "$epochs" --batch 64 --threads 4 --workers 4 \
    --lr "$lr" --sigma-cells 1.5 --init-weights "$init"
else
  "$python" experiments/keypoint_variants/train_hand_presence_wide.py --data "$data" --freihand "$freihand" --negatives "$negatives" \
    --output "$output" --device cuda:0 --epochs "$epochs" --batch 64 --threads 4 --workers 4 \
    --lr "$lr" --sigma-cells 1.5
fi
