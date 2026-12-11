# Section 14 — Evaluation Metrics

Status: COMPLETE (ASSD added this phase; all listed metrics implemented + tested).

Evidence: metrics/metrics.py; tests/test_losses_metrics.py + tests/test_master_completion_gaps.py (new); verification/evidence/metric_recomputation.json (19/19 exact).

## Classification (classification_report)
accuracy, macro precision/recall/F1, weighted F1, OvR ROC-AUC + PR-AUC (NaN-safe single-class), MCC, Cohen's κ, confusion matrix, per-class precision/recall(sensitivity)/specificity/F1/support, ECE-15, Brier, NLL ✓ shapes [N,C]; edge cases tested vs known values.

## Segmentation
Dice, IoU, sensitivity, specificity, precision, volume-diff (2D, empty-mask conventions explicit: both-empty Dice=1 counted separately) ✓; BraTS WT/TC/ET region Dice ✓; HD95 (spacing rank-normalized FIX this phase — 2D RuntimeError found+fixed+test) ✓; **ASSD ADDED this phase** (both-empty=0, one-empty=NaN; analytic 0.5 for 1px shift test) ✓. BraTS ASSD from saved masks executed: WT 6.99 / TC 11.08 / ET 4.20 mm (patch64 local; evidence/master_evidence.json).

## Selective prediction
risk_coverage: AURC, selective risk + accepted accuracy @50/70/80/90/95/100% ✓; error-rejection derivable as 1−risk_at_coverage (documented). Thresholds validation-fitted only.

## Robustness
MRRS (mean acc_corr/acc_clean) + per-cell degradation in outputs/selective/*.json ✓; missing-modality degradation from BraTS ablation JSONs ✓; domain-wise degradation: N/A (no domains — stated, not fabricated).

## Calibration
ECE15 + adaptive/classwise (evaluation/research/calibration.py) ✓.

Aggregation rules: image-level for BRISC (no patient IDs — never patient-level); per-case→mean for BraTS (patient-level cases). Patient vs image reported separately where applicable ✓.
Files changed: metrics/metrics.py (+assd, hd95 spacing fix).
