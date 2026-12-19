#!/usr/bin/env bash
#SBATCH --account=students
#SBATCH --partition=P107-RTX5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=hand-wide-cont
#SBATCH --output=/home/stu/dl/gesture_mouse_vm24/logs/hand-wide-cont-%j.log

set -euo pipefail
cd /home/stu/dl/gesture_mouse_vm24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

python="/home/stu/dl/gesture_mouse_vm24/.venv/bin/python"
"$python" -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_available(), flush=True)'
"$python" experiments/keypoint_variants/train_hand_presence_wide.py \
  --data data/ipn_pose_expanded_20261201 \
  --freihand data/freihand_pose \
  --negatives data/hand_keypoint_negatives/reviewed.json \
  --init-weights runs/hand_presence_wide_scratch_23135/best.pt \
  --output "runs/hand_presence_wide_continue_23135_8ep_${SLURM_JOB_ID}" \
  --device cuda:0 --epochs 8 --batch 64 --threads 4 --workers 4 \
  --lr 0.0003 --sigma-cells 1.5
