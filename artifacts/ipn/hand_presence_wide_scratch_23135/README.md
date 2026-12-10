# Scratch wide hand keypoint model, Slurm job 23135

## Run summary

- Training: VM24 Slurm, RTX 5090; completed all 8 epochs.
- Initialization: random; no pretrained weights.
- Architecture: `presence_wide`, 496,970 parameters, 224 px input (previous scratch model: 318,106 parameters, 192 px input).
- Training data: 18,113 IPN frames plus 8,192 FreiHAND training images with projected official joint annotations (26,305 total).
- Validation: held-out IPN subjects, 4,532 frames. Best checkpoint: epoch 8.
- Checkpoint SHA-256: `aba8a22dc0ac93650b457066fecc561c08fb1e45665fd294d6daf0231aab8f40`.

## Validation and external evaluation

| Metric | Previous scratch model | Job 23135 |
| --- | ---: | ---: |
| IPN validation joint PCK@0.2 | 70.53% | 82.68% |
| IPN validation fingertip PCK@0.2 | 63.75% | 76.40% |
| FreiHAND official eval raw joint PCK@0.2 | 32.93% | 61.48% |
| FreiHAND official eval joint PCK@0.2, presence rejections count as misses | 30.14% | 57.78% |
| FreiHAND official eval raw fingertip PCK@0.2 | 29.11% | 50.22% |
| FreiHAND official eval fingertip PCK@0.2, rejections count as misses | 26.48% | 47.30% |

External evaluation used all 3,960 official FreiHAND evaluation images (83,160 visible joints). It is separate from the 8,192 FreiHAND training images. The evaluation loader was updated to read the presence threshold for the wide architecture; no model or data changes were made for evaluation.

The run changed both training data and model capacity at once, so this comparison does not isolate which change caused how much improvement. The IPN result is the checkpoint-selection validation; FreiHAND is the held-out cross-dataset check. On FreiHAND, the model rejected 323/3,960 frames at the saved presence threshold, so the rejections-as-misses metric is included alongside raw pose accuracy.

## Files

- `best.pt`: selected checkpoint.
- `metrics.json`: epoch history, data manifests, threshold, and best validation metrics.
- `freihand_diagnostics.json`: per-joint, per-finger and presence-gate evaluation.
- `validation.jpg`: IPN validation visualization.
- `freihand_worst_cases.jpg`: eight highest-error accepted FreiHAND predictions beside annotations.
