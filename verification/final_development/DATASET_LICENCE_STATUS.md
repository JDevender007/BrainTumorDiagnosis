# Dataset Licence Status (Phase 1B/Phase 2)

## BRISC 2025 — VERIFIED
- Paper: Fateh et al., Scientific Data 13:361 (2026). Crossref record license field: **CC BY 4.0** (creativecommons.org/licenses/by/4.0) ✓ verified via api.crossref.org/works/10.1038/s41597-026-06753-y.
- Dataset page (local copy): Kaggle DOI 10.34740/kaggle/ds/7632487 per paper references (not independently fetched this phase — secondary provenance).
- Permitted use here: research publication with citation; CC-BY attribution required (manuscript cites paper). No redistribution of dataset files in git (data/ gitignored) ✓.
- Access date/route: **not recorded at acquisition (gap)** — owner to confirm download route/date for journal data-availability statement.

## BraTS 2024 — UNRESOLVED (documented honestly)
- Edition/paper: de Verdier et al. 2024 (arXiv:2405.18368, verified). BraTS data are distributed via registration (Synapse/CBICA) under a data-use agreement prohibiting redistribution — **this audit did not fetch the current DUA text**, and the local copy's access route was inherited from the predecessor project without paperwork in-repo.
- Status: **licence/compliance UNVERIFIED in-repo**. Required before submission: owner records (1) access route + date, (2) applicable DUA terms (no redistribution, citation requirement), (3) confirmation that local research use complies. Until then manuscript/Data-availability must not claim a specific BraTS licence. No BraTS files are in git ✓ (data/ gitignored; subset manifest JSONs only).

## Internal pool / Kaggle pool — UNUSED
Present on disk, excluded from all training/claims (provenance/overlap documented in DATASET_AUDIT.md). Kaggle dataset DOI (10.34740/KAGGLE/DSV/2645886) appears in BRISC paper references — not independently verified this audit; unused anyway.

## Our derived artifacts
Split manifests (cluster assignments, phash values) are original computations — publishable. Checkpoints trained on BRISC/BraTS: releasing weights is a publication decision (derived from licensed data); default in this package: checkpoints local only, not in git. Code: MIT (LICENSE file).
