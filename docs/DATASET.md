# Dataset Documentation

See `research_audit/dataset_audit.md`. Key facts:

- BRISC 2025: 6,000 T1 slices; paired masks for 4,793 tumor slices;
  no-tumor → empty mask by label definition. No patient IDs.
- Split: pHash near-duplicate clusters (3,311) → grouped 70/15/15
  (train 3,499 / val 750 / test_local 751), seed 42. Official test (1,000)
  reserved for final evaluation once per config.
- BraTS 2024 local subset: 200 cases, 39 patients, patient-level split
  27/5/7 patients (129/26/45 cases). Labels 0=bg,1=NETC,2=SNFH,3=ET,4=RC.
  Regions: WT={1,2,3,4}, TC={1,3,4}, ET={3}.
- Internal/Kaggle pools on disk overlap BRISC sources and have unresolved
  provenance → excluded from training/headline claims.
- Manifests: `data/splits/brisc_cluster_split.json` (committed),
  `data/splits/brats_split.json` (build via `python -m datasets.brats --build-manifest`).
- Datasets are gitignored and must never be committed (licence/restriction).
