# Reproducibility Checklist

Exact commands + outcomes recorded during build (Dec 10–11) and this audit. Legend: PASS = executed successfully with evidence; PARTIAL = executed on existing envs, clean rerun not done.

| Step | Command | Outcome |
|---|---|---|
| Install (local) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` + `pip install -r requirements.txt` | PASS (build-time; global py3.13 env has torch 2.11+cu128, sklearn/scipy/nibabel present) |
| Install (AMD) | droplet marketplace image + `docker exec rocm pip install scikit-learn scipy nibabel tqdm` | PASS (verified Dec 10) |
| BRISC split manifest | `python -m datasets.manifest --brisc-root data/external/brisc2025/brisc2025 --out data/splits/brisc_cluster_split.json` | PASS (3,311 clusters; committed) |
| BraTS manifest | `python -m datasets.brats --build-manifest` | PASS (27/6/6 patients) |
| Unit tests | `python -m pytest tests -q` | PASS 14/14 (audit run, 29 s) |
| Smoke train | `python -m experiments.run --config configs/brisc_multitask.yaml --smoke` | PASS local + droplet |
| Train (BRISC) | `python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion reliability` (+ queue scripts) | PASS 19/19 runs on MI300X |
| Evaluate | `python -m evaluation.evaluate --checkpoint ... --config ... --split official_test` | PASS all runs |
| Ensemble/temp/selective | `python -m evaluation.selective_eval` (3 parallel workers) | PASS 9/9 groups |
| BraTS train/eval | `experiments.run_brats` + `evaluation.brats_eval --modality-ablation` | PASS subset24 both arms |
| Aggregate/stats | `python -m evaluation.aggregate --runs outputs/runs` | PASS (36 comparisons) |
| Figures | `python -m visualization.figures ...` + fig8/10/11/12 scripts (temp scripts in session; fig1/2/3/6/7/9 in-repo) | PARTIAL (fig8/10/11/12 generation scripts were session temp files — regenerate via outputs/figures/ contents; in-repo generator covers 1,2,3,6,7,9) |
| Manuscript build | `python -m manuscript.build_docx` / `build_pdf` | PASS DOCX + reportlab PDF (no pandoc) |
| Metric recomputation | this audit: `verification/evidence/metric_recomputation.json` | PASS 18/19 exact (see METRIC_RECOMPUTATION.md) |
| Checkpoint load | audit probe: all 22 best.pt load_ok | PASS |

## Determinism notes
Seeds recorded per run (run_info.json). Nondeterministic ops: CUDA/ROCm convolution atomics (cross-device bitwise differences expected); shot-noise corruption was nondeterministic pre-fix (generator not passed) — fixed, tested, and selective results regenerated after fix. DataLoader: BRISC augmentation RNG is per-sample-index seeded (worker-count independent); shuffle via seeded generator.

## Gaps
- Clean-environment (fresh venv/container) end-to-end rerun not performed in audit window — PARTIAL.
- Fig8/10/11/12 scripts not committed to repo (outputs exist); fold them into visualization/figures.py before submission for full figure reproducibility.
- requirements.txt intentionally leaves torch unpinned (per-hardware installs documented) — exact versions recorded in evidence JSON + amd_environment.md instead of a lockfile.

## Update 2026-12-11 (second audit)
New commands verified: `python -m experiments.research.evaluate_proposed --arm reliability --seed 42 --smoke` (droplet PASS full runs), `python -m experiments.research.selective_study` (local PASS), `corruption_study` (PASS after split-key fix), `ablation_study` (PASS), `visualization.research` figures (PASS), `manuscript.build_docx/build_pdf` (PASS; PDF reportlab fallback). Tests: 27 passed. Clean-env from-scratch rerun still not executed (PARTIAL stands). Fig8/10/11/12 generators remain session scripts (outputs exist) — fold into figures.py (CRITICAL_FIXES F4).
