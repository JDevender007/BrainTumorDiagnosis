# Final Research Assessment — Master R&D Programme (Phases 1–8)

## Evidence table (only allowed statuses)
| Requirement | Evidence required | Status | Supporting report |
|---|---|---|---|
| Novel architecture | Literature comparison, mathematical contribution, ablations | PARTIALLY VERIFIED | literature_review.md; novel_architecture_report.md (CUGE implemented+tested+feasibility; full ablations NOT COMPLETED, superiority NOT demonstrated) |
| Patient-independent performance | Verified patient IDs, grouped split, patient-level metrics | PARTIALLY VERIFIED | patient_independent_validation.md (BraTS grouping verified 0 overlaps, pilot n=4; BRISC: NOT VERIFIED — no identifiers exist) |
| External validation | Independent dataset + locked-model evaluation | NOT COMPLETED | external_validation_report.md (UCSF-PDGM CC BY 4.0 verified; download ACCESS BLOCKED pending owner approval + BraTS-overlap exclusion) |
| Clinical readiness | Clinical evaluation, safety evidence, regulatory assessment | NOT VERIFIED | clinical_readiness_gap_analysis.md (research prototype only) |

## 1. Existing project status
Verified multi-audit research codebase (32 tests), 19 BRISC runs recomputed exact, BraTS subset pilot, mature evaluation stack (metrics incl. ASSD/HD95, DeLong, conformal/threshold extensions), honest negative-results record. Droplet destroyed; all artifacts local.

## 2. Research gaps before work
Novel architecture not demonstrated; patient-independence unverified (BRISC impossible, BraTS pilot); external validation absent; clinical readiness absent. (research_gap_assessment.md)

## 3. Literature findings
Uncertainty-conditioned exchange (Ren MICCAI23), modality-adaptive fusion (Zhao MICCAI22), missing-modality calibration (Lee MICCAI26), synergistic interaction (DSI-Net TMI21) occupy generic mechanisms. Duplicate-aware BRISC benchmarking occupied Oct/Nov 2026. Differentiator narrowed to counterfactual-utility supervision. (literature_review.md)

## 4–8. Architecture, math, implementation, baselines, ablations
CUGE specified mathematically (spatial entropy-conditioned exchange + counterfactual utility BCE), implemented reusing standard components, 4 unit tests pass, ablation switches verified. Baselines exist (5 cls-only + concat/attention/reliability arms, 3 seeds primaries). Feasibility (subset/3-epoch/random-init): CUGE val acc .667 vs concat .527, val-gaussian .397 vs .227 — explicitly NOT evidence. Full ablation protocol specified, NOT RUN (est. ~30 GPU-h local).

## 9. Leakage audit
BRISC: cluster-grouped split 0 spanning; official overlap reconciled across definitions (402 unique/776 pairs τ6-vs-3499; 431 pairs τ4-vs-5000 ≈ published 439; pixel-exact 98≈104). Threshold sensitivity executed. BraTS: patient overlaps 0 verified by script this phase.

## 10. Patient-independent evaluation
BraTS grouped protocol verified (full 27/6/6 patients; subset 16/4/4). BRISC NOT VERIFIED (no IDs in manifest/dataset). Patient-level metrics: BraTS per-case only, pilot.

## 11. External validation
NOT COMPLETED. UCSF-PDGM verified (495 patients, CC BY 4.0, 142GB, TCIA DOI 10.7937/tcia.bdgf-8v37) as segmentation-only candidate with mandatory BraTS-overlap exclusion. REMBRANDT/TCGA specifics UNVERIFIED (not fetched).

## 12. Robustness & calibration
30-cell grid exact; MRRS ranking; calibration clean-good (.010) → corrupted collapse (.632, temp .587); conformal sets hold coverage only via size inflation (3.23/4 under noise).

## 13. Explainability
GC lift 3.56× random-119 (pituitary 0.94× failure); GC++ 2.05× < GC 3.01× (n=24); IG/occlusion implemented, full faithfulness NOT COMPLETED.

## 14–15. Clinical risk & regulatory
Research-only intended use; risk register (7 hazards); safeguards partial/no OOD gate; regulatory frameworks listed preliminarily, no compliance claimed; RD level 1–2/5.

## 16–17. Reproducibility & statistics
Clean-venv verified; lockfile; per-run records; registry generated. Stats: paired bootstrap/McNemar/Holm/DeLong; saturation honestly reported; group-bootstrap refinement pending.

## 18. Limitations
See limitations.md (8 items).

## 19. Publication suitability
Current evidence supports an evaluation-focused submission (Sci Rep-type) after mandatory terminology/citation corrections (novelty audit). CUGE adds a testable mechanism but, without the full ablation protocol + full BraTS + external validation, does NOT support TMI/top-tier methodological claims. HYPOTHESIS NOT SUPPORTED for gate/consistency/disagreement; CUGE hypothesis UNTESTED at publication scale (feasibility only).

## 20. Next steps (approval-gated)
(1) Full CUGE ablation protocol local (~30 GPU-h, owner approval). (2) Full BraTS 200-case grouped run (spend approval; cloud recommended). (3) UCSF-PDGM download + overlap-excluded frozen eval (approval, 142GB). (4) Group-bootstrap CIs + IG/occlusion faithfulness ($0 CPU/GPU-minutes). (5) Manuscript corrections per novelty audit.

## Final assessments
Research contribution: PARTIALLY VERIFIED (evaluation + falsifications; CUGE pending). Methodological novelty: NOT VERIFIED at publication standard. Experimental reliability: VERIFIED (exact recomputation, clean-env tests). Generalization: NOT VERIFIED (no external/patient-independent BRISC evidence possible). Clinical evidence: NOT VERIFIED. Publication readiness: READY AFTER OWNER INFORMATION + mandatory corrections for evaluation venue; NOT READY for TMI-tier methodological claims.
