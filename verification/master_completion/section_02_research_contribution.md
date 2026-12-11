# Section 2 — Project Objective & Research Contribution

Status: COMPLETE (reassessment). Evidence: outputs/research_selective/selective_results.json; outputs/tables/table_main_results.md; §5/§15 docs.

Provisional direction was "reliability-aware joint classification+segmentation under domain shift, missing modalities, uncertainty". Evidence does NOT support reliability-awareness as a superiority contribution.

## Demonstrated contributions
1. Leakage-aware evaluation protocol: pHash-cluster split (3,311 clusters, 0 spanning); quantification of 40.2% official-test overlap; full + dedup metrics for all arms.
2. Multitask > classification-only (paired p=0.0013, statistics.json) — joint training helps classification.
3. Uncertainty stack that works: deep ensembles + temperature scaling + entropy selective prediction (recomputed exact).
4. BraTS modality-dropout trade-off on subset24 (robustness to missing modalities at small clean-Dice cost).

## Partially demonstrated
- Presence consistency: neutral clean, worse under corruption.
- Grad-CAM localization: lift present for glioma/meningioma, absent pituitary.

## Negative / unsupported (preserved)
- Reliability gate superiority: FALSIFIED (MRRS .743 < concat .761 < attention .793; gate near-constant).
- Cross-task disagreement selective signal: FALSIFIED (AURC worse than cls-entropy all arms; dedup CI includes 0).
- Calibration transfer under corruption: FALSIFIED (ECE .010→.632; temperature recovers ~none).

## Stronger evidence-backed framing (adopted in manuscript title)
"Reliability, Uncertainty, and Robustness Evaluation ... under Dataset Contamination and Image Degradation" — an evaluation/falsification contribution, not an architecture claim. Future directions: revised reliability estimator trained against corruption outcome (not IoU>0.5), full BraTS, external-site validation (all need new approval/resources).
