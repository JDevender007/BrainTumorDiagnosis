# Section 24 — Scientific Integrity

Status: COMPLETE (independent audit performed; unresolved items are owner-blocked facts, honestly listed — audit itself complete).

## Checks
- Provenance/licences: BRISC CC-BY verified; BraTS UNRESOLVED (owner paperwork) — manuscript does not claim a BraTS licence ✓.
- Subject independence: BRISC never patient-level (no IDs) ✓; BraTS patient-disjoint verified 0 violations ✓.
- Split integrity: cluster split 0 spans (recomputed ×2); official-test contamination disclosed, never claimed eliminated ✓.
- Leakage: train/val clean; test overlap 40.2% inherent to official split ✓ dedup reported.
- Labels: BRISC mapping + BraTS 0-4 verified in loaders; empty-mask conventions explicit ✓.
- Statistics: sampling units correct; DeLong ceiling result reported as non-estimable, not superiority ✓.
- Metrics: 19/19 exact recompute; BraTS mask recompute exact; ASSD added with tests ✓.
- Citations: 28 verified (3 direct DOI); preprints labelled; no invented DOIs ✓.
- Novelty/clinical claims: grep-audited zero forbidden claims in final manuscript ✓. Reliability/disagreement/calibration-transfer hypotheses labelled FALSIFIED wherever mentioned.
- Reproducibility: clean-env PASS; gaps documented (Section 18) ✓.
- Authorship/ethics/funding/COI: placeholders [TO CONFIRM] — NOT invented; AMD-credit disclosure draft present for owner approval ✓.
- Data/code availability: no public claim until owner-approved push ✓; no restricted data in git ✓.

## Classification of statements
Results (measured, traced) / Hypotheses (RQ1–9 with falsifications) / Negative findings (gate, consistency, disagreement, calibration-collapse, GC++<GC) / Limitations (Section 13 manuscript) / Future work (full BraTS, external val, revived gate) / Unverified statements: NONE presented as fact (DARE-FUSE, BraTS licence, journal fees explicitly marked unverified).
No figure/table/reference/claim exceeds evidence (independent reviews: verification/ + FINAL_INDEPENDENT_REVIEW.md + master reports).
