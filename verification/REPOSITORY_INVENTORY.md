# Repository Inventory

Root: `D:\BrainTumorDiagnosis` · Branch `main` · HEAD `dfd8bd4238ca8967636857d64f690566dd17eda3` (2026-12-11) · Tracked files: 104 · Working tree clean at audit start. Evidence: `evidence/inventory.json`.

## Top-level map (33,222 files excl. .git/__pycache__; 32,936 under data/)
- Code: `datasets/` (6), `models/` (7), `losses/` (2), `training/` (2), `metrics/` (2), `evaluation/` (9), `experiments/` (3), `visualization/` (2), `tests/` (5)
- Configs: `configs/` (4 YAML: brisc_multitask, brisc_baselines, brats_seg, brats_subset)
- Docs/research: `literature/` (6), `research_audit/` (3+), `docs/` (2), `manuscript/` (29 incl. figures/DOCX/PDF), `supplementary/` (1), `compute/` (5), `reproducibility/` (7)
- Artifacts (gitignored): `data/` (datasets+manifests), `outputs/` (186 files: runs/metrics/figures/selective/pullback)

## Entry points (12 modules with main guards)
experiments/run.py, experiments/run_brats.py, evaluation/evaluate.py, evaluation/brats_eval.py, evaluation/selective_eval.py, evaluation/aggregate.py, datasets/manifest.py, datasets/brats.py, visualization/figures.py, manuscript/build_docx.py, manuscript/build_pdf.py, manuscript/graphical_abstract.py. All `--help` verified working during audit.

## Findings
- Hardcoded paths: only droplet IP `134.199.194.49` in `compute/progress.cmd`, `reproducibility/download_chunks.ps1`, `upload_dataset_chunks.ps1`, `amd_environment.md` (ops scripts, LOW). No `C:\Users` paths in research code; no `/content/` paths.
- Secrets: 0 secret-like assignments found (regex scan; locations-only recording).
- TODO/FIXME: 0 in tracked code/docs.
- Empty files: 2 zero-byte logs under outputs/ (trivial).
- Largest files: `outputs/pullback/checkpoints.tar.gz` 1.28 GB (duplicate of pulled checkpoints — delete after verification), `.../eval_official_test/predictions.npz` 178 MB (float fg maps, reliability s42 only pulled), Kaggle zip 156 MB inside data/ (unused pool, gitignored).
- Duplication: checkpoints exist twice (outputs/runs/*/best.pt + outputs/pullback/outputs/runs/*/best.pt) by design of pull-back verification — remove pullback copies after final sign-off to save 1.3 GB.
- No notebooks, no Dockerfiles (droplet container is provider-supplied), no submodules (`git submodule status` empty), no CI config.

## Critical files
`models/multitask.py`, `models/encoders.py`, `models/fusion.py`, `losses/losses.py`, `training/trainer.py`, `datasets/brisc.py`, `datasets/manifest.py`, `datasets/brats.py`, `evaluation/evaluate.py`, `evaluation/selective_eval.py`, `experiments/run.py`, `data/splits/brisc_cluster_split.json`, `data/splits/brats_split.json`, `data/splits/brats_subset_manifest.json`.

## Update 2026-12-11 (second audit)
Branch now `research/novelty-development` @b489e1c; tracked files 184 (was 104). New trees: models/research/, losses/research/, evaluation/research/, experiments/research/, visualization/research/, tests/research/, configs/research/, novelty_development/. Total files 33,524. Hardcoded-path/secret/TODO scans re-run: only droplet IP in ops scripts; no secrets. Entry points now incl. experiments/research/evaluate_proposed.py (all --help verified in build phase).
