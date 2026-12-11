# Independent Review (strict journal-reviewer stance)

## Assessment by dimension
1. **Significance:** Moderate. Value is methodological (decontaminated evaluation + falsification-grade negatives), not a new algorithm. Suitable for a methods/evaluation venue or workshop-track journal; a top-tier methods journal would scope it as benchmark/audit paper.
2. **Literature coverage:** Strong after novelty phase (26 matrix records 2015–2026 incl. MELBA'26, MedIA'24/25, MICCAI'26, NeurIPS'26 closest works). Remaining gap: ResNet/DenseNet direct DOI pages now verified; no systematic PubMed/ScienceDirect full-text review claimed (API-record level).
3. **Research gap:** Real but narrow — corruption-conditional selective prediction with dedup evaluation was untested when pre-registered; result is negative (extends MELBA). Framing is honest.
4. **Methodological validity:** High for BRISC claims (protocol, val-only fitting, exact recomputation). BraTS subset (n=4 test) is pilot-grade — labelled as such everywhere.
5. **Dataset quality:** BRISC CC-BY verified; BraTS licence paperwork unresolved (must fix before submission if journal requires provenance statement).
6. **Data leakage:** Train/val clean (verified); official test overlap 40.2% inherent — disclosed with dedup numbers. This is the paper's most important limitation and also its most useful warning to the field.
7. **Baseline fairness:** Same splits/protocol/preprocessing; seed counts disclosed (single-seed baselines labelled).
8. **Statistical validity:** Paired image/cluster bootstrap + McNemar + Holm; no significant fusion differences claimed; effect sizes reported.
9. **Metric selection:** Complete suites both tasks; empty-mask handling explicit; HD95 present for BraTS (masks not persisted — PARTIAL).
10. **Reproducibility:** Strong (configs, manifests, hashes, exact recomputation) except clean-env rerun (being closed this phase) and fig-generator session scripts (now consolidated).
11. **Uncertainty analysis:** Complete incl. negative disagreement result; MC raw passes not persisted (limitation).
12. **Explainability:** Random-sample Grad-CAM lift 3.56× (pituitary 0.94×) — honest, modest, no clinical claim.
13. **Robustness:** Deterministic 30-cell grid + corruption calibration collapse reported; synthetic ≠ external (stated).
14. **Segmentation evaluation:** BRISC exact recompute; BraTS arithmetic exact, mask-level PARTIAL.
15. **Limitations:** Visible in manuscript §13 + dedup reporting.
16. **Manuscript quality:** Complete sections, traced numbers, no forbidden claims (grep-verified). Title now evaluation-framed. Author block incomplete (owner input needed).
17. **Reference quality:** 28 verified entries; 3 weakest-provenance now direct-verified this phase.
18. **Figure quality:** Publication formats (PDF vector + 300dpi PNG), captions with n/conditions; Fig4/5 are panels of Fig3 (declared).

## Issue register
| # | Severity | Issue | Evidence | Required correction | Blocks submission? |
|---|---|---|---|---|---|
| R1 | Major | BraTS test n=4 cases | brats_eval_test.json per_case | Scope claims (done) or full run (optional, needs spend approval) | No (disclosed) |
| R2 | Major | BRISC official-test contamination 40.2% | leakage_recomputation.json | Dedup reporting (done) | No (disclosed) |
| R3 | Major | Reliability/disagreement hypotheses falsified | MRRS + AURC CIs | Keep negative framing (done) | No |
| R4 | Minor | Journal PDF formatting (reportlab fallback) | manuscript/final/*.pdf | Pandoc/LibreOffice pass | Minor fix |
| R5 | Minor | Author block placeholders | cover_letter.md | Owner fills | Minor fix |
| R6 | Minor | BraTS licence paperwork | DATASET_PROVENANCE_FINAL.md | Owner records access route | Minor fix |
| R7 | Optional | Full BraTS 200-case | subset documented | Only with spend approval | No |

## Verdict
Publishable as an evaluation/negative-results paper after minor fixes (R4–R6). No critical/major undisclosed issues. Decision: **READY AFTER MINOR FIXES** (consistent with verification/).
