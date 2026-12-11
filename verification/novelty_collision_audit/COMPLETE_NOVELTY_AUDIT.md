# Complete Novelty Audit — BrainTumorDiagnosis (2026-12-11)

## Decision: B. Incremental contribution suitable for an evaluation-focused venue.

Not A: the leakage/cluster-grouping core directly overlaps two peer-reviewed 2026 papers published BEFORE this project's experiments (git history 2026-12-10/11; Huang et al. 2026-10-08; Vajjhala et al. 2026-11-19), so priority/first-of-kind claims are indefensible. Not C/D: substantial non-overlapping empirical content remains (joint consumed-mask multitask comparison, corruption-conditional selective falsification, calibration-collapse measurement, BraTS modality-dropout pilot, threshold-sensitivity and conformal extensions executed this audit), and no fabricated data were found — issues are terminological/methodological-reporting corrections, listed in SCIENTIFIC_INTEGRITY_AUDIT.md.

## What collides
- Duplicate detection (pHash), cluster grouping, leakage quantification, dedup-aware splitting, frozen/standard backbones with linear-probe-style fairness, Holm-corrected paired tests, calibration/selective analysis: all directly overlapping (see NOVELTY_COLLISION_MATRIX.csv, 14 items classified).
- Huang et al. additionally performed the size-matched contaminated-vs-screened causal-style contrast (5 seeds, hierarchical bootstrap) and screen-recall calibration (5.8%) that we did not.
- Vajjhala et al. additionally performed visual/ECC pair-precision review, threshold sensitivity τ∈{0,2,4,6,8}, in-pool-vs-official distribution-shift controls, and DINOv2 frozen-feature comparison.

## What remains distinctive (incremental extensions, honestly framed)
1. Joint classification+segmentation with consumed predicted mask vs matched fusion/consistency arms (3 seeds) — neither collision paper tests reliability gating or presence consistency (both absent there; B tests multitask-vs-single-task + 6 post-hoc interventions, different estimands).
2. Corruption-conditional selective-prediction falsification (disagreement < entropy, dedup paired CI) — neither paper studies corruption-conditioned abstention.
3. Calibration collapse quantification under strong noise with temperature non-recovery (ECE .010→.632→.587) — A reports under-confidence of linear heads on clean filtered test; B reports clean ECE .0324; neither measures corruption collapse.
4. BraTS volumetric modality-dropout pilot (n=4 test) — orthogonal dataset/task.
5. New this audit (stored predictions only, $0): duplicate-threshold sensitivity of dedup accuracy for 3 arms × 2 pools × τ∈{0,2,4,6,8,10}; split-conformal coverage clean + Gaussian-noise (calibrated on same-condition validation).

## Mandatory corrections before any submission (detail in SCIENTIFIC_INTEGRITY_AUDIT)
- Replace "pre-registered" (5 occurrences in SciRep ms) — no external registry; see PRE_REGISTRATION_VERIFICATION.
- Cite both collision papers prominently; reposition leakage content as independent replication/extension, remove any first/unique language.
- Disclose τ=6 aggressiveness (dedup removes 54.8% of official test vs full train pool at τ6) vs published τ=4 precision analyses; define counting (unique test images vs pairs) everywhere.
- State dedup pool definition (cluster-train 3,499 in headline dedup; official-5,000 sensitivity now provided).

## Evidence quality
Counts reconciled exactly under matched definitions (BRISC_LEAKAGE_RECONCILIATION); 19/19 metrics recomputed previously; threshold/conformal analyses executed this audit from stored artifacts (threshold_sensitivity.json, conformal_comparison.json). No historical results modified.
