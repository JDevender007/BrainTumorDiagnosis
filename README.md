# BrainTumorDiagnosis — Reliability-Aware Multi-Task Learning

Clean-slate research project (Dec 2026): brain tumor **classification +
segmentation** under distribution shift and image degradation, with
uncertainty-guided selective prediction.

> The predecessor project was archived by owner instruction to
> `D:\BrainTumorDiagnosis_OldArchive\models_and_results\` (205 checkpoints,
> results JSONs) and its code deleted. This repository contains only the new
> implementation. Datasets were reused from the old project's `data/` tree
> (not in git).

## Research questions

1. Does **reliability-conditioned fusion** (gate from segmentation entropy,
   foreground mass, classifier⇄segmentation disagreement, image-quality
   proxies) improve robustness/selective risk over concatenation and free
   attention fusion — especially under corruption?
2. Does **tumor-presence cross-task consistency** help or harm (negative transfer)?
3. Do **MC dropout / deep ensembles / temperature scaling** stratify risk
   usefully (risk–coverage) under degradation?

## Data (never committed)

- **BRISC 2025** (primary, paired 2D): `data/external/brisc2025/brisc2025/`
  — 6,000 T1 slices, 4 classes; segmentation masks for tumor slices (4,793).
  Official test (1,000) untouched until final eval. Train pool is split by
  **near-duplicate clusters** (pHash): 3,311 clusters → train 3,499 / val 750 /
  test_local 751 (`data/splits/brisc_cluster_split.json`, seed 42).
  BRISC has **no patient IDs** — splits are cluster-grouped image-level,
  never patient-level.
- **BraTS 2024** (3D arm): `data/raw/BraTS2024/` — 200 local cases ×
  (t1n,t1c,t2w,t2f,seg), patient-level split. Separate 3D U-Net pipeline;
  modalities ablated at inference (E07). Not uploaded to the GPU droplet by
  default (44.6 GB); see `compute/training_schedule.md`.

## Layout

```
configs/      brisc_multitask.yaml · brisc_baselines.yaml · brats_seg.yaml
datasets/     brisc.py · brats.py · corruptions.py · phash.py · manifest.py
models/       encoders.py · fusion.py · heads.py · multitask.py (proposed)
              baselines.py · unet3d.py
losses/       losses.py (CE/focal, Dice+BCE, DiceCE-3D, presence consistency)
training/     trainer.py (2D multitask + 3D BraTS, correct grad-accum)
metrics/      classification / segmentation / calibration / selective metrics
evaluation/   evaluate.py · uncertainty.py · robustness.py · explainability.py
              statistics.py (paired bootstrap, McNemar, Holm) · brats_eval.py
experiments/  run.py (BRISC) · run_brats.py (BraTS)
visualization/ figures.py (from measured JSONs only)
literature/   literature_database.csv · references.bib (verified only) · *.md
research_audit/  dataset/leakage/architecture audit for THIS project
compute/      GPU budget/usage/schedules (AMD MI300X droplet)
reproducibility/ AMD env, install + experiment commands
manuscript/   manuscript draft · cover letter
outputs/      runs/<run>/{config_used.yaml,best.pt,history,metrics} (gitignored)
```

## Quick start

```bash
python -m datasets.manifest            # build BRISC cluster split (once)
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --smoke
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion reliability
python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt \
    --config outputs/runs/<run>/config_used.yaml --split official_test
python -m pytest tests -q
```

AMD MI300X execution (verified Dec 2026): droplet `brain-tumor-research`
(ATL1, $1.99/hr vs $100 credit) — see `reproducibility/amd_environment.md`.

## Honesty rules

- No number appears in README/manuscript unless it traces to a
  `metrics.json`/`training_history.json` in `outputs/runs/`.
- Test split evaluated once per final config; model selection on validation only.
- Negative results (fusion/consistency/robustness) are reported as measured.
- No clinical-readiness claims. Research code only.
