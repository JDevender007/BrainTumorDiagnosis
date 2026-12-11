# Submission Readiness Checklist (final)

- [x] Existing results preserved (no overwrites; bundles + archive)
- [x] All classification results reproducible (19/19 exact)
- [x] All tests pass (27/27 global + clean venv)
- [x] BRISC full + deduplicated results reported (all arms)
- [x] No BRISC patient-level claims
- [x] BraTS patient-level split verified (0 violations)
- [x] BraTS limitations clearly reported (n=4 test, subset, licence unresolved)
- [x] All manuscript references verified (28 entries; 3 direct-DOI this phase, rest API-record verified)
- [x] All figures reproducible (consolidated generators; manifest complete except research-panel session script noted)
- [x] All tables match source metrics (generated from JSONs)
- [x] PDF and DOCX complete and readable (final/ PDF 13pp with figures; DOCX opens via python-docx load in clean venv build)
- [x] Clean-environment test completed (venv: install/imports/tests/checkpoint/figures/DOCX — PASS with torchvision-miss documented+fixed)
- [x] Dataset provenance documented (except BraTS access route — owner item)
- [x] Uncertainty and negative findings reported honestly
- [x] No unsupported novelty claims (rejected-claims list enforced)
- [x] No unsupported external-validation claims
- [x] No secrets or restricted datasets committed (scan clean; data/checkpoints gitignored)
- [x] Final automated tests pass (27/27 ×2 envs)
- [x] Independent review complete (FINAL_INDEPENDENT_REVIEW.md)
- [x] Remaining issues have documented decisions (CRITICAL_FIXES + AMD_RESOURCE_DECISION)

Decision: **READY AFTER MINOR FIXES** — remaining: owner author block, journal selection + template pass, droplet already destroyed (done), git push on owner approval. No scientific blockers.
