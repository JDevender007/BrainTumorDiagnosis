# Independent Review — Final (Phase 10/15)

Reviewer stance: skeptical external journal reviewer. Evidence: verified artifacts only (see FINAL_TEST_REPORT, METRIC_VALIDATION_FINAL).

## Major concerns
1. **Incremental contribution:** No new architecture survives scrutiny (gate falsified, consistency neutral, disagreement negative). Paper is correctly repositioned as evaluation/negative-results — reviewers at methods journals may still desk-reject for limited novelty; evaluation-focused venues preferred. *Blocks top-tier methods journals; does not block honest submission elsewhere.*
2. **BraTS test n=4:** Any BraTS generalization language would be unsupported — manuscript scopes it as pilot ✓. Full run remains the single largest evidence upgrade available (needs spend approval).
3. **Official-test absolutes:** 98.6–99.1% accuracies under 40.2% contamination must never be quoted without dedup companions — manuscript complies ✓.

## Minor concerns
- PDF is reportlab fallback (not journal template) — formatting pass needed post-selection.
- Cover-letter author block incomplete (owner input).
- 3 DOIs verified directly this phase; remaining bib entries verified via API records (preprint status labelled).
- Fig4/Fig5 are panels within Fig3 (declared in manifest).

## Unsupported claims found
None in current manuscript (grep-audited). Historical predecessor claims (SOTA/external/clinical) were deleted with the old project and are not repeated.

## Missing evidence (acknowledged)
BraTS masks for droplet run (now regenerable locally — done for STD patch64), MC raw passes (procedure added), clean-env bitwise GPU reproducibility (CPU-verified instead).

## Recommendation
**READY AFTER MINOR FIXES.** Submit to an evaluation-friendly venue (see JOURNAL_COMPARISON recommendation: Scientific Reports first choice pending owner verification of its author instructions/APC). Do not submit to a venue requiring architectural novelty without reframing expectations.
