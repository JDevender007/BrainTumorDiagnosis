# Dataset Audit

Evidence: counts recomputed on disk 2026-12-11; `evidence/leakage_recomputation.json`; QC overlays `evidence/qc/`.

## A. BRISC 2025 (primary 2D paired task)
- Source/paper: Fateh et al., Scientific Data 13:361 (2026), DOI 10.1038/s41597-026-06753-y — **VERIFIED** via Crossref (license CC-BY 4.0 per Crossref license field) + arXiv:2506.14318 page.
- Local copy: `data/external/brisc2025/brisc2025/` with dataset-bundled `manifest.csv` (+sha256 sidecars). Access date/download route not recorded in repo (PARTIAL provenance paperwork — record before submission).
- Counts (verified): classification train 5,000 (Glioma 1147/Meningioma 1329/Pituitary 1457/NoTumor 1067), test 1,000 (254/306/300/140); segmentation train 3,933 pairs, test 860 pairs. Segmentation ⊂ classification tumor slices (4,793); no-tumor slices have no mask file → empty mask by label definition (disclosed).
- Format: JPEG slices (mixed sizes, mostly 512×512 sampled), PNG masks 512×512 uint8 anti-aliased (threshold ≥128 in loader). No patient IDs in filenames; plane/sequence in filenames (ax/co/sa, t1).
- Split unit: **near-duplicate cluster** (pHash≤6 union-find; 3,311 clusters, largest 103) for train/val (3,499/750/751 incl. internal test_local). Official test untouched by training. **Not patient-level.**
- Leakage: train↔official-test near-dup overlap recomputed **402/1000 (40.2%)**, exact pHash 61 (6.1%), filename overlap 0. Severity **HIGH for absolute accuracy claims**; mitigated by dedup-subset reporting (s42 reliability: full .9890 vs dedup .9849 on 598).

## B. BraTS 2024 (3D arm)
- Reference: de Verdier et al. 2024 (arXiv:2405.18368, VERIFIED) — post-treatment glioma, sub-regions ET/SNFH/NETC/RC. Local labels 0..4 match (0 bg,1 NETC,2 SNFH,3 ET,4 RC); WT={1,2,3,4}, TC={1,3,4}, ET={3} in `metrics.region_dice_3d` ✓.
- Local copy: 200 cases ×5 NIfTI (t1n,t1c,t2w,t2f,seg), all readable during build-phase audit, 182×218×182 @1mm. **Access route/licence for the local copy is not documented in-repo (PARTIAL)** — BraTS normally requires Synapse registration; record provenance before submission. Do not redistribute.
- Subjects: 39 patients by case prefix (dataset naming convention; treated as patient ID per BraTS naming — noted as filename-derived). Patient-level split recomputed: **0 overlap** (full 27/6/6 patients 136/32/32 cases; subset24 16/4/4 patients/cases). Note: with 200 cases/39 patients, "cases" are longitudinal exams per patient prefix in this local copy.
- Subset24 (used for actual training): evenly-spaced 16/4/4 from full manifest; full 200-case training NOT done (documented scope limit).

## C. Internal classification pool (`data/raw/classification`, 11,148)
Present on disk, **not used** for training/claims in this project. Provenance undocumented (predecessor audit: Kaggle-style filenames). Exclusion is correct.

## D. Kaggle brain-tumor pool (`data/external/kaggle_brain_tumor`)
Present (incl. 156 MB zip), **not used**. Local Training extraction incomplete (no pituitary folder). Dataset DOI exists via BRISC reference list (10.34740/KAGGLE/DSV/2645886) — not independently verified in this audit. Exclusion documented.

## E. BraTS-Africa
Not on disk. No access/licence verified. No external-validation claim made. Correct handling.

## Limitations (all datasets)
No patient-level independence for 2D tasks; BRISC masks single-annotator-pipeline (expert-reviewed per paper); BraTS subset test n=4 cases.

## Update 2026-12-11 (second audit)
Counts/manifests unchanged (BRISC cluster manifest, BraTS full+subset). Dedup flags recomputed and saved (outputs/research_selective/dedup_flags.npz: overlap 402/1000). Dedup metrics now computed for **all** multitask arms (outputs/tables/table_dedup_all_arms.md). BraTS subset24 manifest patient-disjoint re-verified (0 violations). Licences: BRISC CC-BY verified; BraTS local licence still undocumented in-repo (stands).
