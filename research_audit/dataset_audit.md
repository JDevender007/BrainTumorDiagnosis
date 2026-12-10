# Dataset Audit (new project, 2026-12-10)

## BRISC 2025 (primary)
- On disk: `data/external/brisc2025/brisc2025/` — classification_task train 5,000
  (Glioma 1147 / Meningioma 1329 / Pituitary 1457 / No Tumor 1067), test 1,000
  (254/306/300/140); segmentation_task train 3,933 pairs, test 860 pairs.
- Segmentation images ⊆ classification images (4,793 tumor slices);
  the 1,207 classification-only images are exactly `no_tumor` (empty mask by label definition).
- Masks 512×512 uint8 anti-aliased → threshold ≥128. Image/mask sizes match (sampled).
- Bundled manifest.csv present (dataset-provided sha256s).
- **No patient IDs** in filenames. Near-duplicate structure: pHash(≤6) union-find
  over train pool → 3,311 clusters, largest 103. Cluster-grouped split
  70/15/15 seed 42 (train 3,499 / val 750 / test_local 751), manifest
  `data/splits/brisc_cluster_split.json` (committed). Official test untouched
  until final evaluation. All CIs are image/cluster-level, never patient-level.

## BraTS 2024 (local subset, 3D arm)
- 200 cases × 5 NIfTI (t1n,t1c,t2w,t2f,seg), all readable, 182×218×182 @1mm.
- Labels 0..4 (NETC rare: ~0.27M voxels vs SNFH ~11.8M). Patient-level split
  by case prefix (39 patients → 27/5/7). Val/test patient counts are small:
  report per-case + patient counts.
- BraTS-Africa: not on disk; access unverified. No external BraTS claim.

## Other pools on disk (NOT used for training in this project)
- Internal classification pool (11,148) and Kaggle pool overlap BRISC's source
  images (predecessor audit measured 74–95% near-dup overlap). Provenance of
  the internal pool is undocumented. They are therefore excluded from training
  and from headline external claims; optional de-duplicated external sanity
  checks only, clearly labelled.
- Kaggle Training copy is incomplete (no pituitary folder).

## Train↔official-test overlap (measured 2026-12-10)
pHash(≤6) near-duplicate check of official test (1,000) against cluster-train
(3,499): **402/1,000 test images (40.2%) have a near-duplicate in train**
(61 exact pHash matches). The official split therefore carries inherent
leakage inflation. Reporting rule: headline = full official test AND
de-duplicated subset (598 images). Example (reliability seed42, preliminary):
full acc 0.989 vs de-duplicated 0.985 vs overlap-only 0.995.

## Leakage controls in this project
1. Cluster-grouped split (no near-dup spans train/val).
2. Official BRISC test evaluated once per final config; selection on val only.
3. Augmentation train-only; corruption applied at eval only (except the
   explicitly-labelled modality-dropout *training* ablation on BraTS).
4. No patient-level language for 2D results.
