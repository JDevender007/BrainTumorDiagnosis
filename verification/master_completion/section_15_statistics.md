# Section 15 — Statistical Analysis

Status: COMPLETE (DeLong added this phase).

Evidence: evaluation/statistics.py (paired_bootstrap_ci, mcnemar_test, holm_correct, **delong_test NEW**), evaluation/research/statistical_tests.py (paired_dice_bootstrap), outputs/statistics/statistics.json (36 comparisons), tests/test_master_completion_gaps.py::test_delong_known_cases.

## Procedures verified
- Paired bootstrap (2000×, image-level BRISC / case-level BraTS): multitask-vs-cls p=0.0013; fusion differences ns.
- McNemar exact on paired errors + Holm correction across families ✓ effect sizes (Cohen dz) in statistics.json.
- Paired Dice bootstrap ✓.
- **DeLong paired AUC test ADDED**: placement-value variance/covariance, tie handling 0.5, normal-approx z/p. Known-case tests: separated scores p<0.05; identical scores degenerate-handled.
- **Executed this phase** (evidence/master_evidence.json): tumor-vs-no-tumor AUC on official test — reliability/concat/attention all AUC=1.000 (saturated; DeLong z=NaN = difference non-estimable), reliability vs DenseNet-cls AUC diff p=0.41 ns. Interpretation: ceiling effect under contamination — NOT evidence of superiority; reported as limitation.

## Sampling unit discipline
BRISC: image/cluster-level only (no patient IDs — correlated slices never treated as independent patients; cluster bootstrap variant documented in research selective study). BraTS: case(=patient prefix) level ✓.
Files changed: evaluation/statistics.py (+delong_test).
