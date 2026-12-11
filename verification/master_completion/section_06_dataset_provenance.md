# Section 6 — Dataset Investigation & Provenance

Status: PARTIAL (BraTS access/licence owner-blocked). Evidence: verification/final_development/DATASET_PROVENANCE_FINAL.md + DATASET_LICENCE_STATUS.md.

| Dataset | Source | Licence | Contents | Patient IDs | Splits here | Status |
|---|---|---|---|---|---|---|
| BRISC 2025 | Fateh et al. Sci Data 2026; Kaggle DOI 10.34740/kaggle/ds/7632487 (paper refs) | CC BY 4.0 VERIFIED (Crossref) | cls train 5000/test 1000; seg 3933/860 pairs; JPEG+PNG masks | NONE | pHash-cluster 3499/750/751 (seed42) + official test eval | Verified; access date/route unrecorded (owner paperwork) |
| BraTS 2024 | de Verdier arXiv:2405.18368 | UNRESOLVED in-repo (normally registration/DUA) | local 200 cases/39 patients, 182×218×182, t1n/t1c/t2w/t2f, labels 0-4 | case prefix = patient proxy | patient-level full 27/6/6; subset24 16/4/4 | Licence/access BLOCKED on owner records; not redistributed |
| BraTS-Africa | not present locally | — | not downloaded (no approval) | — | — | NOT USED; no external-validation claim |
| Internal pool | predecessor project | undocumented | 11,148 imgs | unknown | — | EXCLUDED from training/claims |
| Kaggle pool | Kaggle | per-dataset (unverified here) | Testing 1311/Training 3881, no pituitary | none | — | EXCLUDED (overlap 74–95% with BRISC sources) |

Compliance: BRISC use = research + citation under CC-BY ✓; no dataset files in git (data/ gitignored) ✓. BraTS: local research use only; compliance UNVERIFIED until owner records access route/DUA. No dataset downloaded this phase. No external validation established anywhere.
