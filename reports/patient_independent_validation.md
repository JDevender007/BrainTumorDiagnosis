# Patient-Independent Validation (Phase 5)

Evidence: scripts/verify_patient_groups.py output → verification/master_completion/evidence/patient_group_verification.json (re-run this phase).

## BRISC 2025 — patient-independent performance NOT VERIFIED (impossible with available metadata)
Bundled manifest.csv fields contain no patient/study/series/volume/institution/scanner identifiers; filenames encode index+class+plane only. Dataset paper distributes no patient IDs. Therefore: no grouped split can be constructed, no patient-level metrics can be computed, and similarity-based "pseudo-patients" must never be labelled patients (Huang et al. show screens recover only 5.8% of same-patient pairs). Our evaluation remains duplicate-aware IMAGE-level (pHash-cluster grouped, 0 clusters spanning) — correctly labelled everywhere. Leakage prevention audit: normalization fixed (ImageNet constants, not fitted); calibration/thresholds validation-fitted only; checkpoint selection validation macro-F1 only; official test used once per final config (plus dedup/threshold sensitivity analyses on stored predictions this cycle — evaluation-only, no fitting).

## BraTS 2024 — patient-grouped protocol VERIFIED, evidence pilot-scale
Verified this phase: full manifest (brats_split.json) train 136 cases/27 patients, validation 32/6, test 32/6, patient overlaps 0/0/0. Subset24: 16/16, 4/4, 4/4 patients, overlaps 0. Case→patient = prefix before final suffix (multiple cases/timepoints per patient correctly co-assigned). Existing trained evidence: subset24 STD+MDP (test n=4 cases/4 patients) — patient-grouped but underpowered; patient-level aggregation = per-case volumetric metrics (no slice aggregation applicable). Full 200-case patient-grouped training/evaluation: NOT COMPLETED (compute/spend approval gate, Phase 4 estimate: cloud GPU recommended; local 4GB patch training multi-day).

## Leakage-prevention checklist
Preprocessing fitted on train only ✓ (fixed constants / per-case z-score) · augmentation train-only ✓ · calibration val-fitted ✓ · thresholds val-quantile ✓ · selection val-only ✓ · test untouched for fitting ✓ · duplicate screening documented ✓. Residual risk: undetected same-patient slices in BRISC (unquantifiable without IDs) — stated in all manuscripts.

Status summary: BRISC patient-independence NOT VERIFIED (metadata-impossible); BraTS patient-grouping PARTIALLY VERIFIED (protocol verified; full-scale metrics NOT COMPLETED).
