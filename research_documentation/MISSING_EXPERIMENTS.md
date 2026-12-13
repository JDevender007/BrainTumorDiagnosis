# Missing-Experiments Checklist (Phase 10, deliverable 8)

| # | Experiment | Why needed | Blocked by | Est. cost |
|---|---|---|---|---|
|M1|Full BraTS 200-case STD+MDP training + full-test eval with masks|Replace n=4 pilot with patient-grouped evidence (136/32/32)|AMD GPU capacity (full since Dec 12)|Cloud ~4–8h ≈ $8–16 (parallel) or local 30ep ~8–14h $0|
|M2|External validation on UCSF-PDGM (filtered download, BraTS-overlap exclusion, frozen ckpts)|Any generalization claim|Download approval (142GB full / ~30–50GB filtered; disk free 90.7GB)|Storage + eval GPU-hours|
|M3|CUGE full multi-seed protocol (30ep, 3 seeds, ablations)|Revive-or-kill utility-gating hypothesis at publication standard|Local ~30 GPU-h; medium result already negative — deprioritized|Local $0, time only|
|M4|Group-bootstrap CIs for all primary comparisons|Match [8] rigor|Nothing — $0 CPU from stored probs (partially done)|Minutes|
|M5|IG/occlusion full faithfulness (n=119, perturbation curves)|Explainability claims beyond smoke|Nothing local|~1 GPU-h|
|M6|Conformal at α{.01,.05,.1} × corruption severities 1–3|Complete selective picture|Nothing — stored signals|CPU minutes|
|M7|BraTS licence/access documentation|Submission ethics statement|Owner records (MISSING)|$0|

Status key: M1/M2 NOT COMPLETED (capacity/approval-blocked); M3 NOT COMPLETED (deprioritized after negative medium result); M4–M6 feasible now $0; M7 MISSING (owner).
