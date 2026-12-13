# Phase 8/9 — Critical Reviewer Assessment & Simulated Responses (SIMULATED — not actual journal reviews)

## Editor-style overall assessment (simulated)
A rigorously executed evaluation study whose contribution is methodological honesty: it quantifies benchmark leakage under matched definitions, falsifies three popular mechanisms with paired statistics, and measures degradation-conditional uncertainty. Significance is high for the BRISC user community; novelty is evaluative rather than architectural. Recommendation if submitted to a soundness-oriented journal: **minor-to-major revision** (clarifications + BraTS scoping already largely addressed in v4; remaining items below). For TMI specifically, desk-rejection risk on methodological-innovation grounds remains — simulated here, not a prediction.

## Reviewer 1 — Methodology (simulated)
**R1.1 (Major)** τ=6 decontamination is more aggressive than the precision-audited τ=4 of [8]; 54.8% of test flagged vs full pool risks discarding valid data.
**Response (draft):** Agree on sensitivity; headline conclusions shown ranking-robust τ∈[0,10] (Section IV-A) and τ=4 reconciliation reported (431 vs 439 pairs). *Change made in v4:* threshold-sensitivity subsection + pool/τ stated at every dedup figure.
**R1.2 (Major)** Image-level bootstrap understates uncertainty vs group bootstrap [8].
**Response:** Partially agree. Group-bootstrap CIs computed for primary comparison coincide to ~0.001 (959 groups/1,000 images); disclosed as limitation with refinement path. *Change:* limitation + Appendix Q2.
**R1.3 (Minor)** BraTS n=4 test cannot support modality conclusions.
**Response:** Agree — labelled pilot throughout, no significance claimed; full run specified as future work. *Change:* pilot scoping already in Sections IV-F/V; none further possible without new compute.

## Reviewer 2 — Novelty & significance (simulated)
**R2.1 (Major)** Incremental over [6][8]: what is new?
**Response:** Delta stated in Introduction: fine-tuned consumed-mask multitask ablation + corruption-conditional selective/calibration + threshold sensitivity — none in [6][8]. Contribution type reclassified honestly as methodological-evaluative/replicative. *Change:* contribution taxonomy + closest-prior-work delta paragraphs.
**R2.2 (Major)** Gate failure may reflect weak gate design rather than concept failure.
**Response:** Partially agree — three supervision philosophies now reported (IoU gate, entropy conditioning, counterfactual utility at reduced scale), all ≤ concatenation; burden-of-proof framing added. *Change:* Section IV-G + Appendix Q4.

## Reviewer 3 — Presentation & reproducibility (simulated)
**R3.1 (Minor)** Abstract/front matter dense; ensure ≤250 words + index terms. **Response:** 236 words, terms present. Done.
**R3.2 (Minor)** Figures must be embedded at first citation with units/n. **Response:** 5 figures embedded with captions stating n/split. Done in v4 build.
**R3.3 (Minor)** Declarations incomplete (authorship/funding/AI). **Response:** Placeholders cannot be fabricated by authors' assistant; Declarations section now structures every required item for owner completion. *Change:* Declarations section added.

## Checklists (simulated)
Major revisions: novelty framing (done v4), τ/pool disclosure (done), BraTS scoping (done), bootstrap limitation (done).
Minor revisions: abstract length (done), figure embedding (done), declaration completion (OWNER pending), reference renumbering at production (pending typesetting).
Editorial: terminology consistency (pre-specified not pre-registered — done), table numbering by appearance (done v4).

**Integrity note:** these are simulated reviews generated for preparation; no real journal feedback has been received.
