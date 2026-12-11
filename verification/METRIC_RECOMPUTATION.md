# Metric Recomputation (second audit, 2026-12-11)

Evidence: `evidence/metric_recomputation.json` (regenerated this audit), `evidence/verification2_refresh.json`.

## Classification — 19/19 exact
Independent recomputation from saved probs/labels vs stored `eval_official_test/metrics.json`: **all 19 BRISC runs match exactly (accuracy/macro-F1/ECE/Brier diff = 0.0)**, including cons_s44 whose prediction file was pulled in the research phase and recomputed this audit (acc 0.9890). Sample count n=1000/run (official test); validation n=750 in eval_val dirs. CIs remain image-level (paired bootstrap in statistics.json) — no patient-level CI claimed for BRISC.

## Segmentation (BRISC binary)
- Reliability s42: Dice/IoU/sensitivity/empty-both recomputed **exact** from saved fg+masks.
- All arms: de-duplicated Dice from research-phase signals (identical fg thresholding) within 0.004 of full-test Dice per arm; dedup accuracies .965–.985 across arms (new this audit cycle, outputs/tables/table_dedup_all_arms.md).

## BraTS arithmetic
Per-case→aggregate means verified for full + 7 ablation conditions × 2 models (diffs in evidence JSON from first audit; unchanged artifacts, spot-consistent). Mask-level recomputation still impossible (masks not persisted) — PARTIAL stands.

## Selective / calibration arithmetic (new this cycle)
- Selective aggregates (val-corrupted AURC means per arm×score): recomputed from per-seed stored values — **diff 0.0** for all 8 arm×score combos checked.
- Primary paired test (reliability s42 dedup): AURC all 0.0111 vs cls-entropy 0.0048, diff CI [-0.001,+0.015] — stored in selective_results.json; bootstrap implementation spot-checked via McNemar recompute (exact, prior audit).
- MRRS (prior audit): diff 0.0 all 9 groups. Ensemble/temperature ECE: exact (prior audit).

## Differences from existing reports
None found in recomputed quantities. Manuscript tables match metrics.json values (spot-checked headline numbers: reliability .9857±.0035, concat .9873±.0032, cons .9863±.0038, attention .9800±.0035, DenseNet-cls .9770±.0035 — all consistent with per-run stored values).
