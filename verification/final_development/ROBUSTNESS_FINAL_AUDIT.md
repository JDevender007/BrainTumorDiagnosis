# Robustness Final Audit

Evidence: outputs/selective/*.json (30-cell sweep per group, seed42), outputs/research_selective/corruption_calibration.json, datasets/corruptions.py + tests/test_corruptions.py.

## Protocol (verified in code)
- Grid: 10 corruption types × 3 severities = 30 cells (gaussian/shot/impulse noise, gaussian blur, motion blur, brightness, contrast, pixelate, jpeg-like, bias field) applied in [0,1] pixel space before normalisation, seeded per cell/batch (apply_corruption with explicit torch.Generator; shot-noise generator bug found pre-audit, fixed, determinism test-locked).
- Same protocol all arms; clean results reported separately; MRRS = mean(acc_corr/acc_clean) — arithmetic recomputed exact (diff 0.0, 9 groups).
- Research phase added severity-2 (index1) selective evaluation on validation for 6 corruption types across 15 runs (signals stored, 183 npz).

## Results summary
MRRS (val, seed42): ConvNeXt .840 > attention .793 > Swin .776 > concat .761 > reliability .743 > ResNet .732 > consistency .713 > DenseNet-cls .695 > EfficientNet .652. Gaussian noise severity-2 collapses accuracy (reliability s42 val acc .989 clean → ~.22 smoke subset; full-val per-cell in selective jsons). Calibration under corruption fails (ECE .632) and temperature does not restore it.

## Claim discipline
Synthetic corruption robustness only — manuscript makes no hospital/site generalization claim; no external dataset exists in this project for domain generalization (term used only to state its absence). BraTS missing-modality ablation is separate (real modality zeroing, subset24) and labelled pilot-scale.
