# Phase 10 — Final Deliverables Index & Submission Readiness

| # | Deliverable | Path | Status |
|---|---|---|---|
|1|Project audit report|PHASE1_PROJECT_INVENTORY.md|DONE|
|2|Experimental verification report|PHASE2_EXPERIMENTAL_AUDIT.md (+evidence/)|DONE|
|3|Research contribution report|PHASE4_CONTRIBUTION_NOVELTY.md|DONE|
|4|Critical literature review database|PHASE3_LITERATURE_REVIEW_AND_GAP.md + literature/references.bib (36 verified)|DONE|
|5|Research gap identification report|PHASE3 (gap section, 4-test analysis)|DONE|
|6|Complete research manuscript|manuscript/CONSOLIDATED_MANUSCRIPT_v5.{md,docx} + _v5_IEEE.pdf (10pp; v4 retained)|DONE|
|7|Reproducible figures and tables|outputs/figures/ (18 verified) + visualization/figures.py + FIGURE_TABLE_PLAN|DONE|
|8|Missing-experiments checklist|MISSING_EXPERIMENTS.md|DONE|
|9|Reviewer-style critical assessment|PHASE8_9_REVIEWER_ASSESSMENT_AND_RESPONSES.md (simulated)|DONE|
|10|Manuscript revision report|v3→v4 changes: gap/contribution framing, appraisal+operationalization tables, argument-structured discussion, declarations, reviewer appendix, reproducibility para (git history)|DONE|
|11|Verified reference database|literature/references.bib + PHASE6_7 audit (0 dup, 0 orphans)|DONE|
|12|Journal submission readiness checklist|Below|DONE|

## Submission readiness checklist
- [x] Claims traced to artifacts; negatives preserved; no fabricated refs/results
- [x] Citations two-way clean; figures verified; tests 36 pass
- [x] Limitations/ethics/declarations structured
- [ ] AUTHOR block (affiliation/email/ORCID/CRediT) — OWNER MISSING
- [ ] Funding/COI/AI-disclosure final wording — OWNER MISSING
- [ ] BraTS access/licence paperwork — OWNER MISSING
- [ ] IEEEtran production typesetting (this PDF is layout-equivalent draft) + figure embedding at journal size — production step
- [x] Full BraTS run — COMPLETED 2026-12-14 (M1): 8 trainings + ablation + reduced-data, masks recomputed exact; droplet destroyed after verified pull-back

Decision: **READY AFTER OWNER INFORMATION** for an evaluation-focused venue (Scientific Reports first choice per prior comparison); **NOT READY for TMI-tier novelty claims** without M2 (external validation) evidence. Acceptance never guaranteed.

## Addendum 2026-12-14 — v5
Manuscript deliverable #6 superseded by v5 (`manuscript/CONSOLIDATED_MANUSCRIPT_v5.{md,docx}` + `_v5_IEEE.pdf`, 10 pp): full-scale BraTS (§IV-F, Table IV), missing-modality ablation with case-level bootstrap, reduced-data check, supplementary configuration ablations (§IV-H, Table V). Abstract 244 words; citations 35/35 two-way clean; tests 36 pass (incl. weighted-CE device fix in `losses/losses.py`). Evidence: `evidence/brats_full_recompute.json`, `evidence/brats_supplementary.json`. Droplet `brain-tumor-brats2` destroyed 2026-12-14 (console-confirmed).
