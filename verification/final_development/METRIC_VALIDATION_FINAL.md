# Metric Validation — Final

Evidence: verification/evidence/metric_recomputation.json (regenerated 2nd audit), outputs/tables/*.md, outputs/statistics/statistics.json, outputs/selective/*.json, outputs/research_selective/selective_results.json + corruption_calibration.json.

## Classification (official BRISC test n=1000; val n=750)
19/19 runs recomputed **exact** (acc/macro-F1/ECE/Brier diff 0.0). Full suite per run in metrics.json: accuracy, macro precision/recall/F1, weighted-F1, OvR ROC-AUC + PR-AUC, MCC, κ, per-class precision/recall(sensitivity)/specificity/F1/support, confusion matrix, ECE15, Brier, NLL. Balanced accuracy = macro-recall (reported in per-class table; not a separate headline). Inference: reliability 67.8 ms/batch1 (RTX3050 local), 18.43M params, ckpt 74.4 MB (outputs/figures/efficiency.json).

## Segmentation
- BRISC: Dice/IoU/sensitivity/specificity/precision/volume-diff recomputed exact for reliability s42 (full fg+masks); dedup Dice for all multitask arms from research signals (within .004 of full). Empty-mask: both-empty Dice=1 counted separately (14% s42). No post-processing/threshold tuning on test (0.5 fixed).
- BraTS subset24: WT/TC/ET Dice + HD95 per-case arithmetic exact (HD95 from stored per-case eval; masks not persisted for recompute — PARTIAL). HD95 spacing 1mm isotropic (verified header zooms in build audit).

## Dedup evaluation (all arms, research phase)
outputs/tables/table_dedup_all_arms.md: dedup acc .965–.985 vs full .976–.991 across 12 multitask runs; dedup Dice within .004/arm. Excluded: 402/1000 test images (pHash≤6 vs train cluster pool); method + flags in outputs/research_selective/dedup_flags.npz.

## Calibration
ECE15 + adaptive ECE + classwise ECE (evaluation/research/calibration.py) + Brier/NLL in corruption_calibration.json: clean ECE ~.01; Gaussian-noise val ECE .632 (reliability s42), temperature-scaled .587 — calibration does not transfer under corruption (reported, not hidden).

## Uncertainty/selective (summary; detail in UNCERTAINTY_FINAL_AUDIT.md)
AURC/selective-risk/AUROC recomputed exact from stored signals; H-D falsified (see below).

## Statistics
36 paired comparisons (McNemar exact + 2000× paired bootstrap, image-level, Holm) + selective primary paired test (dedup AURC diff CI includes 0). Effect sizes (Cohen dz) in statistics.json. No patient-level BRISC inference anywhere.
