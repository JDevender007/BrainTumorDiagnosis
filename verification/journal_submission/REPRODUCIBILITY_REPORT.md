# Reproducibility Report

## Environment & lockfile
- Headline runs: Python 3.13, PyTorch CUDA (local RTX 3050, torch 2.11+cu128 global) and ROCm 10.2/torch 2.15.0+rocm10.2.0 (AMD MI300X droplet, destroyed per owner instruction; historical records preserved).
- **Lockfile created this phase:** verification/journal_submission/requirements-lock.txt (42 packages from clean venv D:\bt_clean_env_test: torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy/scipy/scikit-learn/pandas/matplotlib/seaborn/pillow/tqdm/PyYAML/nibabel/pytest/python-docx/reportlab versions as frozen). Global env versions differ (CUDA torch) — metric-level results reproduced across both; bitwise GPU identity not expected/claimed.

## Seeds, manifests, artifacts
- Seeds 42–44 primary arms (set_seed + DataLoader generator + worker reseeding); per-run config/seed in outputs/runs/*/run_info.json (+config_used.yaml).
- Split manifests tracked: data/splits/brisc_cluster_split.json (3,311 clusters), BraTS manifests; cluster integrity recomputed (0 spanning), BraTS patient overlap 0.
- Checkpoints: 22 best.pt local (outputs/runs/), SHA-256 registry verification/evidence/env_models_checkpoints.json, strict-load verified incl. clean venv.
- Histories: 11/19 pulled (8 droplet-only logs regenerable from configs+checkpoints; metrics/predictions local for all).

## Reproduction commands (local)
```
python -m pytest tests -q -p no:cacheprovider                      # 32 tests
python -m experiments.train_brisc --config configs/brisc_multitask.yaml --seed 42   # example arm (see reproducibility/experiment_commands.md for all)
python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt --split test  # per CLI help
python -m evaluation.brats_eval --checkpoint outputs/runs/brats_subset_unet3d_s42/best.pt --manifest data/splits/brats_subset_manifest.json --split test --save-masks-dir outputs/brats_local/pred_masks_std
python -m manuscript.build_docx --md verification/journal_submission/SCIENTIFIC_REPORTS_MANUSCRIPT.md --out ...docx
```
Pretrained ImageNet weights need network on the target machine (torchvision download) — documented; tests/probes use pretrained=False. Datasets are NOT redistributed (BRISC CC-BY public; BraTS restricted/undocumented access). No secrets in repo (scan clean); no push without owner approval.

## Metric provenance
Every table/figure traces to JSON/NPZ artifacts (FIGURE_TABLE_PLAN). Known historical gaps (documented, never reconstructed as originals): BraTS droplet masks (local patch64 recompute labelled), MC raw passes (export added: evaluate_proposed --mc-passes + demo artifact), 8 histories.
