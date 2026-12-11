# Leakage and Split Audit

Evidence: `evidence/leakage_recomputation.json` (recomputed 2026-12-11 from manifests + image hashes).

## Split units
- **BRISC: near-duplicate cluster (image-level).** No patient IDs exist in BRISC filenames; patient-level splitting is impossible and is **never claimed** (manuscript, README, configs all state cluster/image-level). Clusters spanning splits (recomputed): **0**. Filename overlap train↔test: **0**.
- **BraTS: patient** (case prefix before last `-`, per BraTS naming). Recomputed overlap violations: **0** (full manifest 27/6/6 patients; subset24 16/4/4).

## Duplicate checks (recomputed)
- BRISC train pool: 5,000 images → 3,311 pHash clusters (largest 103) — near-duplicate families are extensive (same scan, different plane/encoding).
- Exact SHA-256 within sampled first 500 train entries: 500 unique, 0 dupes (sample is order-biased to early classes — limited evidence, noted).
- **Train↔official-test overlap (the material finding): 402/1000 test images (40.2%) have a pHash≤6 near-duplicate in cluster-train; 61 exact pHash matches (6.1%).** This is inherent to BRISC's official split (both pools collated from same public sources per dataset paper). Severity **HIGH** for absolute official-test claims. Mitigation in place: de-duplicated subset reported (598 imgs; reliability s42 .9890 full → .9849 dedup), cluster-clean validation used for selection. Residual risk: dedup reporting done fully only for s42 reliability in text; extend dedup computation to all arms from pulled probs (can be done locally from probs_labels + overlap flags — flags saved for s42 only; recompute per-run from probs + test-hash overlap vector).

## Preprocessing/augmentation leakage
- Normalisation: fixed ImageNet statistics (not fitted) for 2D; BraTS per-volume brain-mask z-score computed per case independently (no cross-split fitting) ✓ code-verified in datasets/brats.py `normalize_modality`.
- Augmentation: training-only (BriscPairedDataset augment flag; corruptons eval-only except BraTS modality-dropout *training* arm, explicitly labelled) ✓.
- Test usage: trainer selects on validation; evaluate.py is post-training only; queue scripts eval after training. No threshold/temperature fitting on test (temperature fit on val) ✓. Selective/robustness evaluation used validation split for MRRS; official test used for headline metrics + ensemble/temperature application (temperature fitted on val) ✓.

## Risk classification
- Train/val leakage: **LOW** (cluster-grouped, verified).
- Train/official-test leakage: **HIGH inherent**, transparently reported with dedup subset; relative arm comparisons under identical leakage conditions remain interpretable, absolute values must carry the caveat (manuscript §6.1 does).
- BraTS: **LOW** (patient-disjoint verified; subset selection evenly-spaced within each split, no cross-split case reuse — verified by manifest construction).
- Internal/Kaggle pools: **NOT USED** (would be HIGH risk if treated as independent external sets; correctly excluded).

## Update 2026-12-11 (second audit)
Recomputed: BRISC cluster spans = 0; dedup overlap 402/1000 (saved flags); BraTS patient violations = 0 (full+subset). Dedup accuracy/Dice now reported for **all** multitask arms (outputs/tables/table_dedup_all_arms.md): dedup acc .965–.985 vs full .976–.991. Risk ratings unchanged (train/val LOW; train↔test HIGH inherent, mitigated by reporting).
