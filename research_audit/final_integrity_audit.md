# Final Research Integrity Audit

Date: 2026-12-11 · Scope: clean-slate BrainTumorDiagnosis (this repo)
Old-project archive: `D:\BrainTumorDiagnosis_OldArchive\models_and_results\`

## Acceptance checklist (Part 20)

- [x] Repository audit completed (research_audit/ + predecessor archive manifest)
- [x] Dataset audit completed (research_audit/dataset_audit.md)
- [x] Data leakage investigation documented (cluster split; train↔test overlap 40.2% measured; dedup metrics reported)
- [x] Research gap and novelty analysis completed (literature/novelty_analysis.md; conservative claims)
- [x] Existing baseline reproduced or discrepancies documented (new-protocol baselines trained; predecessor numbers superseded and archived, not reused)
- [x] Proposed architecture implemented (ReliabilityGatedMultiTaskNet + tests)
- [x] Training pipeline tested (local + MI300X smoke/probe/full queues)
- [x] Evaluation pipeline tested (official/val evals for all 19 runs; BraTS full-volume eval)
- [x] Main experiments completed (E01–E06, E08–E11 on BRISC; E07 on BraTS subset24)
- [x] Important ablations completed (fusion ×3 seeds, consistency ×3 seeds, modality-dropout arm)
- [x] Robustness experiments completed (30-cell grid, MRRS per arm, seed42)
- [~] External evaluation completed where data access permits — de-duplicated official test reported; BraTS-Africa/internal/Kaggle headline external claims deliberately not made (provenance/overlap; documented)
- [x] Calibration evaluated (ECE/Brier/NLL all runs; temperature scaling val-fitted)
- [x] Uncertainty evaluated (MC-dropout T=20, ensembles, entropy/MI AUROC, risk–coverage)
- [x] Statistical analysis completed (36 paired comparisons, McNemar + bootstrap + Holm; outputs/statistics/)
- [x] Publication figures generated (Figs 1,2,3,6,7,8,9,10,11,12 + graphical abstract; copies in manuscript/figures/)
- [x] Publication tables generated (outputs/tables/: main, selective, brats)
- [~] Manuscript completed — full draft with measured results (manuscript/manuscript.md + DOCX); PDF generation pending pandoc/LibreOffice availability (command documented)
- [~] References verified — 13 verified (Crossref/arXiv); temperature-scaling & selective-classification records flagged [VERIFY] in literature_database.csv and excluded from references.bib until checked
- [x] Reproducibility instructions tested (local + AMD droplet end-to-end smoke/full runs; commands in reproducibility/)
- [x] GPU spending documented (compute/gpu_usage.csv; billing-verified $13.25 used of $100 by Dec 11 morning check)
- [x] Checkpoints backed up — old project: archived folder (verified). New project: all 21 best.pt (19 BRISC + 2 BraTS) pulled to outputs/runs/*/best.pt + outputs/pullback/, load-tested locally 2026-12-11
- [x] Git history clean and documented (local commits per milestone; not pushed to remote — owner decision)
- [x] Final research integrity audit completed (this file)

## Integrity statements
- No fabricated results: every number in manuscript/tables traces to outputs/runs/*/eval_*/metrics.json, outputs/selective/*.json, or brats_eval_test.json.
- Official BRISC test used for final evaluation per config; selection on validation only.
- Negative results reported as measured: reliability gate (MRRS 0.743 < concat 0.761 < attention 0.793; gate SD 0.007), consistency (no clean gain, MRRS 0.713), Grad-CAM lift only 1.83×.
- BraTS scope honesty: subset24 (16/4/4 cases) due to 44.6 GB dataset vs budget; full 200-case protocol identical code/config documented for rerun. Test n=4 cases — pilot-scale, labelled as such everywhere.
- No clinical claims anywhere.
- Droplet shutdown: via command-line `poweroff` over SSH when responsive (provider-recommended graceful path); console Turn Off used only when SSH was unresponsive under load (provider also tries graceful first). Powered-off reservation billing exists (~$0.9/h inferred) — destroy only after verified pull-back, on owner instruction.

## Remaining before submission (owner decisions)
1. Verify temperature-scaling + selective-classification citations; add to .bib.
2. Generate PDF (pandoc/LibreOffice) if journal requires.
3. Optional: full BraTS 200-case training (upload chunked tar.gz ≈2–3 GB compressed subset already proven path; full set ~15 GB compressed — costed before starting).
4. Push git history to remote; destroy droplet after final verification to stop reservation billing.
