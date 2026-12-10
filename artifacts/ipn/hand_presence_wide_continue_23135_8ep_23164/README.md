# Continued scratch training, Slurm job 23164

## Run summary

- VM24 Slurm, RTX 5090; completed all 8 additional epochs in 2m57s.
- Fine-tuned the best checkpoint from job 23135. No pretrained model was used.
- Same data manifests, model architecture (496,970 parameters, 224 px input), and IPN subject-held-out validation split as job 23135.
- Lower learning rate: `0.0003` (previous run: `0.0015`).
- Best epoch in this continuation: epoch 6.
- Initial checkpoint SHA-256: `aba8a22dc0ac93650b457066fecc561c08fb1e45665fd294d6daf0231aab8f40`.
- Continued checkpoint SHA-256: `dd58950452e6edd2372493c1c1a6de5aa3b05763cef9a14cfb4fa043b4e60f8e`.

## Results

| Metric | Before continuation | After 8 more epochs |
| --- | ---: | ---: |
| IPN validation joint PCK@0.2 | 82.68% | 83.82% |
| IPN validation fingertip PCK@0.2 | 76.40% | 78.50% |
| FreiHAND official eval raw joint PCK@0.2 | 61.48% | 63.05% |
| FreiHAND joint PCK@0.2, presence rejections count as misses | 57.78% | 59.79% |
| FreiHAND official eval raw fingertip PCK@0.2 | 50.22% | 52.22% |
| FreiHAND fingertip PCK@0.2, rejections count as misses | 47.30% | 49.56% |

FreiHAND evaluation used the same 3,960 official evaluation images as before. The continued checkpoint accepted 3,655 images and rejected 305 at its calibrated presence threshold.

The additional epochs produced a small but consistent improvement on both the IPN validation split and the separate FreiHAND evaluation. The continuation is selected by IPN validation PCK, so the FreiHAND change is an external check rather than a selection target.

## Files

- `best.pt`: best checkpoint from the additional 8 epochs.
- `metrics.json`: continuation history, checkpoint provenance, and validation results.
- `freihand_diagnostics.json`: per-joint, per-finger and presence-gate evaluation.
- `validation.jpg`: IPN validation visualization.
- `freihand_worst_cases.jpg`: highest-error accepted FreiHAND predictions beside annotations.
