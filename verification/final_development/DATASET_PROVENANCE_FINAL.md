# Dataset Provenance — Final

## BRISC 2025 (primary)
- Official name/source: BRISC (Brain tumor Image Segmentation & Classification), Fateh et al., Scientific Data 13:361 (2026), DOI 10.1038/s41597-026-06753-y (Crossref-verified). Licence: CC BY 4.0 (Crossref license field). Access: public dataset release (Kaggle DOI 10.34740/kaggle/ds/7632487 per paper refs) — local copy at `data/external/brisc2025/brisc2025/` with bundled manifest.csv + sha256 sidecars (verified 6000/6000 in predecessor audit; local copy intact).
- Access date/download route: **not recorded at acquisition time (unresolved paperwork)** — record before journal submission if journal requires data-provenance statement beyond citation.
- Counts (verified): classification train 5,000 (G1147/M1329/P1457/NoT1067), test 1,000 (254/306/300/140); segmentation train 3,933 pairs, test 860 pairs (tumor slices only; no-tumor = empty mask by definition).
- Images: JPEG T1 slices (512×512 typical), masks PNG binary (anti-aliased, threshold ≥128). No patient IDs.
- Splits: official train → pHash (DCT 8×8, Hamming≤6 union-find) clusters: 3,311 clusters (largest 103) → grouped 70/15/15 seed42 (3499/750/751) in `data/splits/brisc_cluster_split.json`. Exact-duplicate SHA sample (first 500 train): 0 dupes (order-biased sample, noted). Train↔official-test overlap (recomputed): **402/1000 near-dup (40.2%), 61 exact pHash**, filename overlap 0. Full + dedup metrics both retained/published.
- Dedup procedure: test images with any train pHash ≤6 excluded from dedup subset (598 retained); flags in outputs/research_selective/dedup_flags.npz.

## BraTS 2024 (3D arm)
- Edition: BraTS 2024 post-treatment glioma (de Verdier et al. 2024, arXiv:2405.18368 — verified). Modalities t1n/t1c/t2w/t2f; labels 0 bg,1 NETC,2 SNFH,3 ET,4 RC; regions WT/TC/ET as defined in metrics.region_dice_3d.
- Local copy: 200 cases/39 patients, 182×218×182 @1mm, all readable pre-audit. **Licence/access route for the local copy: UNRESOLVED in repo** (BraTS normally requires registration/data-use agreement via Synapse; predecessor-project provenance). Do not redistribute; record access route before journal submission.
- Splits: patient-level (case prefix) full 27/6/6 patients (136/32/32 cases) + subset24 16/4/4 (evenly spaced). Preprocessing: per-mode brain-mask z-score (per case), 96³ patches (subset training), sliding-window eval.
- Subset test n=4 cases → pilot-scale only; no generalization claims.

## Internal pool & Kaggle pool (present, unused)
Internal 11,148 imgs (provenance undocumented), Kaggle Testing 1,311 / Training 3,881 incomplete (no pituitary). Overlap with BRISC sources documented in predecessor audit (74–95%). Excluded from all training/claims. Kaggle zip (156 MB) present in data/external — gitignored, never commit.

## Governance
Datasets gitignored; manifests committed (small JSON). No restricted data in git (verified: tracked files contain no .nii/images). BRISC CC-BY redistribution terms apply to the dataset itself; our derived split manifest is original.
