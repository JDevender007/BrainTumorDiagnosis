# Research Limitations — Final (consolidated)

These limitations are stated in the manuscript (§13) and must not be removed in journal formatting:

1. **BRISC contamination:** 40.2% of official test has near-duplicates in train (402/1000, pHash≤6; 61 exact). Absolute official-test scores are optimistic; dedup subset (598) reported alongside for all arms.
2. **No BRISC patient identifiers:** splits are near-duplicate-cluster (image-level); no patient-level independence or patient-level CIs for 2D tasks.
3. **BraTS scale:** subset24 only (test n=4 cases); HD95/Dice are pilot-scale estimates; full 200-case protocol documented but not executed (dataset size vs budget). Local-copy licence/access undocumented in-repo.
4. **Missing artifacts:** BraTS droplet-eval masks not persisted (local patch64 recompute with saved masks now exists, primary numbers remain patch96 droplet aggregates); raw MC-dropout passes not persisted (aggregates verified; export procedure added + demonstrated on 256-sample demo).
5. **Negative core hypotheses:** reliability gate (near-constant, MRRS worse than concat/attention), presence consistency (neutral clean, worse corrupted), disagreement selective signal (worse than cls entropy) — all preserved and reported.
6. **Calibration collapse:** ECE 0.010→0.632 under strong Gaussian noise; temperature scaling does not restore it. Synthetic corruption ≠ external generalization; no external-site validation exists in this project.
7. **Explainability:** Grad-CAM lift 3.56× on random 119-slice sample (pituitary 0.94×); absolute mass-in-mask small (0.064); not clinical interpretability.
8. **No clinical validation, no deployment readiness, no guaranteed acceptance** — research code + evaluation study only.
9. **Reproducibility caveats:** clean-venv verified on CPU torch (bitwise GPU identity not expected); fig8/10/11/12 generators consolidated this phase (research panel script remains session-generated — outputs + evidence JSONs preserved).
