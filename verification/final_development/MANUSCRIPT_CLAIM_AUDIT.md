# Manuscript Claim Audit (Phase 2/11)

Manuscript: manuscript/manuscript.md (title updated to evaluation framing this phase) → final package manuscript/final/*.
Method: every quantitative sentence checked against artifacts (metrics.json ×19, selective_results.json, corruption_calibration.json, brats_eval_test.json ×2 local recompute, gradcam_stats_random120.json, statistics.json).

## Verified (exact matches)
- Group means±SD (reliability .9857±.0035, concat .9873±.0032, cons .9863±.0038, attention .9800±.0035, DenseNet-cls .9770±.0035) ✓
- Dice means (reliability .8577, concat .8600, attention .8508, cons .8516) ✓
- MRRS ranking (ConvNeXt .840 > attention .793 > Swin .776 > concat .761 > reliability .743 > cons .713) ✓ selective JSONs
- Selective AURC all vs cls-entropy per arm (val-corrupted) ✓ selective_results.json; dedup paired CI [-0.001,+0.015] ✓
- Dedup accuracies .965–.985, Dice within .004 ✓ table_dedup_all_arms.md
- Corruption ECE .010→.632, temp .587 ✓ corruption_calibration.json (reliability s42 val gaussian_noise)
- BraTS subset Dice/HD95 + ablation values ✓ brats_eval_test.json (droplet patch96 primary; local patch64 recompute .712 mean disclosed in audits, manuscript keeps droplet numbers with subset caveat)
- Grad-CAM random-120: lift 3.56×, per-class 2.12/5.28/0.94 ✓ gradcam_stats_random120.json (manuscript updated from earlier 1.83× first-59)
- Overlap 402/1000 (40.2%), 61 exact ✓ leakage_recomputation.json

## Language audit
Forbidden-phrase grep on final manuscript: state-of-the-art 0 · clinically validated 0 · patient-independent 0 · generalizes across hospitals 0 · deployment-ready 0 · superior-to-all 0 · statistically significant 0 (only negated/comparative contexts for "superior"/"clinically" checked line-by-line previously).
Limitations visible in §13 + abstract + §6.1: BRISC contamination, no patient IDs, BraTS n=4 test, missing BraTS masks (droplet run), missing MC raw passes, no external validation, negative gate/disagreement findings, calibration collapse.

## Issues found & fixed this phase
- Title changed to evaluation framing (was reliability-claim title).
- Grad-CAM headline updated 1.83× (first-59) → 3.56× random-120 with selection disclosure.
- Cover letter results sentence filled with measured numbers (prior phase).

## Remaining (owner/journal)
Author block completion; journal template pass (F3); BraTS licence paperwork (owner).
