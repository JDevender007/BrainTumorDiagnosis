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

## Addendum 2026-12-14 (post cloud run)
- **M1 COMPLETED.** Full BraTS 200-case protocol executed on AMD MI300X droplet `brain-tumor-brats2`: 8 trainings (STD+MDP × seeds 42–45, 60 epochs, patch 96), full-test evals with saved masks (256), missing-modality ablation (8/8), reduced-data runs (red50/red25). Local mask recomputation exact (Dice/HD95 diff 0.0, all runs). Results in manuscript v5 §IV-F, evidence `brats_full_recompute.json`. Headline: STD mean Dice 0.7595 vs MDP 0.7322 complete-input; MDP advantage under zeroed T2/FLAIR +0.331 and T1n +0.137 (case-level bootstrap CIs exclude 0).
- Supplementary BRISC batch (19 runs) also executed same droplet and pulled back: baselines seeds 43/44 (3-seed complete), ViT-B/16 (acc 0.866), focal/weighted/uncertainty losses, seg-only, resolution/augmentation/batch/loss-weight variants. Evidence: `brats_supplementary.json`; manuscript §IV-H.
- M2 (external UCSF-PDGM) still NOT COMPLETED — no external-validation claim made. M3 (CUGE full) still NOT COMPLETED (medium negative stands). M4–M6 were completed in earlier phases. M7 (BraTS licence paperwork) still MISSING (owner).
- Droplet destroyed 2026-12-14 after verified pull-back (console-confirmed; SSH dead). Billing stopped.
