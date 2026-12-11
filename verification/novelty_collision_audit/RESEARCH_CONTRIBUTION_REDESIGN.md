# Research Contribution Redesign (using existing data/checkpoints; $0 proposals)

## Executed this audit (stored predictions only — new evidence for revision)
1. **Duplicate-threshold sensitivity** (threshold_sensitivity.json): dedup accuracy vs τ∈{0,2,4,6,8,10} × pools {official 5000, cluster 3499} for reliability/concat/DenseNet-cls s42. Finding: reliability official-pool acc .9888 (τ0,n=894) → .9845 (τ6,n=452) → .9722 (τ10,n=108); DenseNet-cls declines most (.9765→.9668@τ6). Interpretation: rankings preserved; leakage inflation modest AFTER cluster training — contrasts Huang's screened-vs-constructed-contaminated delta (+.026) which measures a different estimand (training-set contamination effect, not test-dedup effect). Hypothesis for revision: "dedup conclusions are threshold-robust for ranking, sensitive for absolute scores" — supported.
2. **Conformal comparator** (conformal_comparison.json): split-conformal (1−p_true, α=.1/.05) calibrated on cluster-val → official test. Clean: coverage .903 full / .876 dedup (nominal .90; dedup selection breaks exchangeability — report honestly), mean set size 0.91, singleton acc .9956 ≈ entropy-selective .9956. Gaussian-noise (calibrated on noisy val): coverage .916 but set size 3.23/4 — conformal survives corruption only by predicting near-all classes; entropy abstention at 90% retention acc .29 (overall collapse). Hypothesis: "conformal sets degrade gracefully (coverage via set size) where entropy abstention cannot maintain accuracy" — supported descriptively.

## Proposed (not executed; approval/compute-gated)
| Proposal | Hypothesis | Baseline | Design (existing artifacts) | Metrics/test | Compute |
|---|---|---|---|---|---|
|R1 Robustness-conditioned fusion|Gate retrained on corruption outcome beats concat MRRS|Concat MRRS .761|Fine-tune gate only on frozen encoders w/ corrupted batches; val selection|MRRS + paired bootstrap|Local GPU hours (checkpoint exists)|
|R2 Calibration-aware selective|Temp-scaled entropy abstention beats raw under moderate corruption|Raw entropy AURC|Stored signals val/test sev1–3|AURC paired CI|CPU minutes (signals stored)|
|R3 Corruption-conditioned uncertainty|Uncertainty rank quality decays by corruption type|Clean AUROC|Stored signals per condition|AUROC by condition|CPU minutes|
|R4 Cluster-aware statistics|Group bootstrap widens CIs vs image bootstrap|Image bootstrap CIs|Stored probs + cluster assignments (test groups via τ4 graph)|Group-bootstrap CIs|CPU minutes|
|R5 Duplicate-threshold sensitivity (full arms)|Ranking robust τ∈[0,8]|τ=6 headline|Stored probs 19 runs|Dedup acc/Dice curves|CPU minutes (extend audit script)|
|R6 Modality-dropout trade-off (full BraTS)|MDP robust at scale|STD|Full 200-case (E2 proposal)|Dice/HD95/ASSD paired|GPU spend approval|

R2–R5 are $0 CPU analyses on stored artifacts — recommended before resubmission; R1 needs modest local GPU; R6 needs approval. No new architecture invented; R1 reuses existing gate with corrected supervision target (documented misalignment).
