#!/usr/bin/env bash
# Run inside the intended GPU Python environment on 107-ustc.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-preflight}"
device="${DEVICE:-0}"
imgsz="${IMGSZ:-416}"
name="${RUN_NAME:-yolo11n_${imgsz}}"
data="${DATASET:-data/gesture_yolo/dataset.yaml}"

preflight() {
    hostname
    command -v python
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
    fi
    python scripts/doctor.py
    python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable in this Python environment"'
}

prepare_data() {
    python experiments/server/fetch_hagrid.py --size "${DATA_SIZE:-30k}" --prepare
}

train_model() {
    if [[ -e "runs/gesture_mouse/$name" ]]; then
        echo "Run exists: $name. Choose a new RUN_NAME to keep checkpoints unambiguous." >&2
        return 1
    fi
    python experiments/server/train.py train --data "$data" --model "${MODEL:-yolo11n.pt}" \
        --device "$device" --imgsz "$imgsz" --epochs "${EPOCHS:-45}" \
        --batch "${BATCH:-16}" --workers "${WORKERS:-4}" --name "$name"
}

evaluate_model() {
    local weights="${WEIGHTS:-runs/gesture_mouse/${name}/weights/best.pt}"
    python experiments/server/train.py evaluate --data "$data" --model "$weights" \
        --device "$device" --imgsz "$imgsz" --name "${name}_test"
}

case "$mode" in
    preflight) preflight ;;
    prepare) prepare_data ;;
    train) preflight; train_model ;;
    evaluate) preflight; evaluate_model ;;
    all) preflight; prepare_data; train_model; evaluate_model ;;
    *) echo "Usage: bash scripts/server_pipeline.sh {preflight|prepare|train|evaluate|all}" >&2; exit 2 ;;
esac
