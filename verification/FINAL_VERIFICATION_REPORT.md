# Final Verification Report — BrainTumorDiagnosis (second independent audit)

Date: 2026-12-11 (second audit, after novelty-development phase) · Mode: read-only (only `verification/` outputs written; no droplet power-on, no credits spent, no training)
Repository: `D:\BrainTumorDiagnosis`, branch `research/novelty-development`, HEAD `b489e1c82598ceff7eff54a3e9874a2875ba0f00`, tree clean at audit start (184 tracked files).
Audit env: Python 3.13.14, torch 2.11.0+cu128, RTX 3050 Laptop 4 GB. Droplet (brain-tumor-research, MI300X) verified OFF this audit (console Offline + SSH timeout) without powering on.

## Executive summary
Since the first verification (PASS 17/PARTIAL 15), the project completed its pre-registered selective-prediction experiments on the MI300X (12 multitask runs × clean+6 corruptions, signals pulled locally), pulled the last missing prediction file, and updated the manuscript. **All 19 BRISC classification results now recompute exactly from saved predictions.** The new headline scientific finding is a second honest negative: cross-task disagreement does **not** improve selective prediction over classification entropy (val-corrupted AURC worse in all 4 arms; dedup paired CI includes 0), extending MELBA-2026's composite-score negative result to the corruption+decontaminated regime. Principal residual risks remain: inherent BRISC train↔test overlap (40.2%, dedup-reported), BraTS subset scale (n=4 test), journal PDF/authorship polish, and the droplet destroy decision (reservation billing while off; balance verified live at $85.41).

**Readiness: READY AFTER MINOR FIXES** (unchanged decision class; blockers narrower — see FINAL_READINESS_DECISION.md).

## Methods & evidence
Evidence regenerated this audit: `evidence/inventory.json` (refresh), `evidence/metric_recomputation.json` (rerun — now 19/19 exact), `evidence/verification2_refresh.json` (manifest integrity, dedup flags 402/1000, BraTS 0 violations, selective aggregate arithmetic diffs 0.0, manuscript phrase grep = 0 hits, bib=28 entries), checkpoint spot-hash verified identical to first-audit registry. Test suite: **27 passed** (14 prior + 13 research). No retraining; selective signals recomputed offline from stored probs (selective_results.json aggregates verified arithmetically exact).

## Key answers
1. **Clean-environment run?** PARTIAL (unchanged) — commands executed on local CUDA + AMD ROCm envs; from-scratch reinstall not repeated.
2. **Datasets identified/licensed/separated?** PARTIAL — BRISC CC-BY verified, BraTS labels verified; BraTS local licence/access still undocumented in-repo.
3. **Leakage?** Train/val cluster-clean (0 spanning clusters, recomputed); official train↔test 40.2% near-dup (unchanged, dedup now reported **for all arms**: dedup acc .965–.985, Dice within .004 of full).
4. **Models match docs?** PASS — plus new research modules (signals/abstention) tested (27 tests); ViT/SimCLR still absent (documented).
5. **Training/selection/testing correct?** PASS — unchanged protocol; selective thresholds/temperature fitted on validation only (new experiments audited for this).
6. **Metrics reproducible?** PASS — **19/19 BRISC classification exact**, seg s42 exact, MRRS/ensemble/temperature exact, selective aggregates exact, BraTS arithmetic exact (mask-level still impossible, PARTIAL).
7. **Suitable metrics?** PASS — full suites as before + adaptive/classwise ECE in research phase.
8. **Uncertainty/calibration/explainability/robustness/external supported?** Uncertainty/calibration arithmetic PASS; explainability PARTIAL (n=59 subset); robustness PASS (deterministic corruptions, incl. shot-noise fix); **no external claim made** (correct).
9. **Novelty distinct?** PARTIAL→honestly negative for architecture/selective-signal claims; protocol+negative-result contribution stands (see LITERATURE_AND_NOVELTY_MATRIX).
10. **Reproducible & manuscript-ready?** PARTIAL → READY AFTER MINOR FIXES.
11. **Must fix before Dec 26:** droplet destroy decision (billing), journal PDF + author block, direct DOI re-verification for ResNet/DenseNet/BraTS-benchmark, fold fig8/10/11/12 generators into repo. No new training required.

## Limitations of this audit
- AMD storage pricing not verified (no tariff page fetched); balance verified live this audit ($85.41).
- BraTS mask-level recompute impossible (masks not persisted); MC raw passes not persisted.
- Clean-environment reinstall not executed.
