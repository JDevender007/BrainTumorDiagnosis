# Phase 4 — Research Contribution & Novelty Justification Report

Contribution type (primary): **methodological-evaluative** (validated protocol + replication). Secondary: empirical (multitask/robustness measurements) and confirmatory-negative (falsified mechanisms). No theoretical/architectural novelty is claimed — see unsupported list.

| # | Contribution | Implemented? (evidence) | Problem addressed | Delta vs prior work | Evidence strength | Limitations |
|---|---|---|---|---|---|---|
|C1|Cluster-grouped BRISC protocol + reconciliation|Yes — splits manifest, hashes_cache, reconciliation report|Leakage-inflated leaderboards|Unifies pair/unique/pool/threshold definitions vs [8][6]|Strong (recomputed ×2 + this audit)|τ=6 conservative; no patient IDs |
|C2|Consumed-mask multitask vs cls-only|Yes — 19 runs, 22 ckpts|Does seg supervision help cls?|Prior BRISC work frozen probes [8] or single-task [3]|Strong (p=0.0013 Holm)|Contaminated ceiling; dedup companion given|
|C3|Fusion ablation (gate/concat/attention/consistency)|Yes — 3 seeds/arm|Mechanism selection|Gate/consistency untested in [6][8]|Strong negative (paired tests)|Single dataset regime|
|C4|Corruption-conditional robustness + calibration collapse|Yes — 30-cell grid, ECE .010→.632|Clean-only validation|Absent in [6][8]|Strong (exact recompute)|Synthetic corruptions only|
|C5|Disagreement-selective falsification + conformal|Yes — stored signals, dedup paired CI|Abstention signal choice|Extends composite-negative [18] to corruption+dedup|Moderate-strong CI incl. 0|Single-signal AUROC condition-dependent|
|C6|Threshold-sensitivity of dedup scores|Yes — all 19 runs, τ∈{0,2,4,6,8,10} ×2 pools|Absolute-score fragility|Extends [8] sensitivity to fine-tuned models|Strong (stored probs)|Descriptive, no refit|
|C7|BraTS modality-dropout pilot|Yes subset24|Missing-sequence robustness|Orthogonal dataset vs [6][8]|Weak-pilot (n=4)|Full run NOT COMPLETED|
|C8|CUGE utility-gated exchange|Implemented+tested, medium negative|Gate supervision signal|Differs from UML evidential [7] by counterfactual target|Negative at medium protocol|Single seed, unstable training|

## Unsupported novelty claims (explicitly NOT claimed)
-_first duplicate-aware BRISC evaluation_ — false given [8] (Nov 2026) and [6] (Oct 2026) precede our Dec 2026 experiments.
- _Novel gating/attention/fusion architecture_ — components standard; two gating philosophies falsified.
- _Patient-independent performance_ — BRISC identifiers unavailable; BraTS grouped but pilot.
- _External/clinical validation or readiness_ — none performed.
- _State-of-the-art accuracy_ — contaminated ceiling + statistical ties forbid ranking claims.

## Bounded defensible claims (wording used in manuscript)
"To our knowledge, based on the searched records in Phase 3, the first evaluation to combine fine-tuned consumed-mask multitask ablation with corruption-conditional selective/calibration endpoints under de-duplicated reporting on BRISC 2025." Each element bounded; search basis documented (Crossref/publisher fetches, Dec 2026).
