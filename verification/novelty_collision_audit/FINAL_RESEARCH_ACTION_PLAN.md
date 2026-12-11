# Final Research Action Plan

## Decision: B — Incremental contribution suitable for an evaluation-focused venue (with mandatory corrections).

### Done this audit ($0, local, originals preserved)
- Both collision papers read in full; side-by-side comparison (LITERATURE_COMPARISON.md).
- Leakage reconciled from raw images under all definitions (BRISC_LEAKAGE_RECONCILIATION.md; hashes_cache artifacts): 402/61 vs 439/104 fully explained.
- Novelty collision matrix (14 items, CSV); pre-registration verified NOT externally registrable; integrity audit (14 checks, 2 mandatory wording fixes).
- Two new $0 analyses from stored predictions: threshold sensitivity (3 arms × 2 pools × 6 thresholds) + conformal comparator (clean + Gaussian-noise).
- Collision papers added to references.bib (verified DOIs).

### Before any submission (owner + text edits)
1. Apply mandatory corrections in RECOMMENDED_PAPER_POSITIONING.md (pre-registered wording ×5, collision citations, pool/τ disclosure, group-bootstrap limitation).
2. Insert threshold-sensitivity + conformal results into manuscript (new subsections; numbers in RESEARCH_CONTRIBUTION_REDESIGN.md).
3. Optional $0 extensions R2–R5 (CPU minutes on stored artifacts) — recommended to strengthen revision.
4. Owner items carried over: author block/ORCID/CRediT/AI disclosure, BraTS licence paperwork, code URL, live journal checks.

### Not started (approval-gated)
R1 gate retraining (local GPU), R6/full BraTS + external validation (spend/download approval). No experiments launched beyond stored-artifact analyses.

### Files
verification/novelty_collision_audit/: COMPLETE_NOVELTY_AUDIT.md, LITERATURE_COMPARISON.md, BRISC_LEAKAGE_RECONCILIATION.md, NOVELTY_COLLISION_MATRIX.csv, PRE_REGISTRATION_VERIFICATION.md, SCIENTIFIC_INTEGRITY_AUDIT.md, RESEARCH_CONTRIBUTION_REDESIGN.md, RECOMMENDED_PAPER_POSITIONING.md, CONFERENCE_AND_JOURNAL_SUITABILITY.md, FINAL_RESEARCH_ACTION_PLAN.md + evidence (reconciliation_raw.json, hashes_cache.npz/json, threshold_sensitivity.json, conformal_comparison.json).
Desktop copies: COMPLETE_NOVELTY_AUDIT + FINAL_RESEARCH_ACTION_PLAN (+ matrix CSV).
