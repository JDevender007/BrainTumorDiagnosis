# Novelty Development — Phase 0/1/2 Report (approval gate)

Branch: `research/novelty-development` (from main @59ef3b2) · Backup: `D:\BrainTumorDiagnosis_backup_20261211.bundle` (git verify OK; outputs/checkpoints are local-disk artifacts inventoried below)
Compute spent this phase: **$0** (no droplet power-on, no training, no downloads beyond literature APIs). Deadline: 26 Dec 2026.

## Phase 0 — Preservation & initial audit ✓
Work completed: repo root/branch/commit/status recorded; verification report, manuscript, architecture docs, novelty analysis read; models/configs/manifests/predictions/checkpoints/metrics inventoried with evidence locations (`novelty_development/PHASE0_evidence_inventory.json`).
Key facts: HEAD dfd8bd4→59ef3b2; 22 run dirs (19 BRISC + 2 BraTS-subset + 1 BraTS-smoke); official metrics local 19/19; probs_labels local 18/19 (missing cons_s44); full predictions.npz local only reliability_s42; best.pt local 22/22 (incl. smoke); selective JSONs 9/9; statistics 36 comparisons; figures 10 PDFs.
Files changed: branch + bundle (outside repo) + this report. Tests: none run this phase (no code changed). Remaining issues carried from verification: see CRITICAL_FIXES F1–F9.

## Phase 1 — Literature investigation ✓
26 verified records in `literature/literature_matrix.csv` (13 prior spine re-verified + 13 new 2024–2026 finds via arXiv/Crossref APIs). Two previously-unverified citations resolved: Guo et al. (arXiv:1706.04599) and Geifman & El-Yaniv (arXiv:1705.08500) — added to references.bib. Three remembered arXiv IDs proved wrong and were corrected from API records (UNETR 2103.10504; Ensembles 1612.01474; Selective 1705.08500) — see citation_verification.md. Deliverables: updated_related_work.md, literature_matrix.csv, novelty_comparison.csv, research_gap_analysis.md, citation_verification.md, rejected_novelty_claims.md, references.bib (+11 entries).

## Phase 2 — Gap selection ✓ (scorecard in research_gap_analysis.md)
Selected: **Candidate D+F** — cross-task disagreement as selective-prediction signal under corruption, evaluated leakage-aware (dedup). Rationale: only candidate with an open, falsifiable question (MELBA 2026 composite-score negative result is clean-data; disagreement-as-score under corruption+dedup untested), zero retraining needed, local compute only.
Rejected as primary novelty: A (MELBA occupies task-aware UQ), B (FedTumor seg-guided head 2026), C (already executed; gate falsified), E (crowded 2026 missing-modality field; subset data), F alone (SASP framework exists generally; ours is BRISC application — retained as protocol contribution).

## Phase 3 sketch (FOR APPROVAL — not implemented)
Method: post-hoc **disagreement-aware abstention**. Signals per sample: cls entropy H(p_cls), seg entropy mean H(fg), disagreement d=|p_cls_tumor − presence(fg)| (noisy-OR, existing code), fg mass. Abstention model: logistic regression on standardized [H_cls, H_seg, d, fg_mass] fitted on validation-clean only; abstain if P(error) > τ with τ chosen for 90% val coverage (pre-registered grid 80/90/95). No test tuning; gate/fusion unchanged (failed gate not repeated). Math, tensor shapes ([B,4] probs, [B,1,H,W] fg, scalars per sample), losses: none (post-hoc) — only if Phase 3 approved, an optional uncertainty-reweighting ablation (Tripodi-style) may be scoped separately with its own budget.
Experiment plan: local inference (RTX3050, pulled checkpoints) arms {reliability, concat, attention}×3 seeds on val-clean + 6 corruptions → selective metrics vs single-signal baselines; dedup-test extension for all arms (local, from pulled probs + overlap flags); paired bootstrap (cluster unit) + Holm. Budget: **$0 cloud**, ~1–2 h local GPU. Droplet stays OFF; destroy decision remains yours separately.

## Gate
Per prompt: no expensive training until gap/hypothesis/plan/budget approved. **Awaiting your approval** to proceed to Phase 3 implementation (models/research/*) + Phase 6/8/9/10/12 experiments as sketched, all local-first. If you prefer a different candidate or full-BraTS expansion, say so before any spend.
