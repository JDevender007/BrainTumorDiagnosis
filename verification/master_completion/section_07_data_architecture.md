# Section 7 — Data Architecture & Preprocessing

Status: COMPLETE. Evidence: datasets/brisc.py, datasets/brats.py, datasets/corruptions.py, tests/test_corruptions.py, QC overlays verification/evidence/qc/.

Verified:
- BRISC cls + seg loaders share BriscPairedDataset: RGB→resize 224 (bilinear image / NEAREST mask), mask threshold ≥128, shared seeded flip for image+mask pair (alignment QC'd visually), fixed ImageNet normalization (not fitted on any split).
- Label mapping BRISC: Glioma/Meningioma/Pituitary/NoTumor (0..3); no-tumor = empty mask by definition (seg uses tumor-slice pairs only in official seg split; multitask uses cls-indexed pairs).
- BraTS NIfTI loader: nibabel, modalities t1n/t1c/t2w/t2f, labels 0..4 (NETC/SNFH/ET/RC), per-case per-modality z-score within brain mask (>0), dropped modality → zeros, 96³ patches (train) / sliding-window (eval), volume+seg cropped identically.
- Orientation/spacing: BraTS 1mm isotropic headers verified in build audit; ASSD/HD95 use spacing tuple (now rank-normalized this phase).
- Augmentation train-only (flip+ColorJitter in training dataset; eval augment=False); corruptions eval-only except labelled BraTS MDP training arm.
- Deterministic validation transforms; per-run seeds in run_info.json; DataLoader generator + worker reseeding.
- BRISC binary masks NEVER conflated with BraTS subregion labels (separate pipelines/metrics) ✓. No cross-dataset pairing ✓.

Implemented this phase: none needed in data pipelines (metric spacing fix in metrics.py, Section 14).
