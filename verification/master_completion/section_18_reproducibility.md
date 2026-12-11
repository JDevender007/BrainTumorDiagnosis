# Section 18 — Reproducibility

Status: COMPLETE (with documented historical gaps). Evidence: verification/final_development/CLEAN_ENVIRONMENT_REPRODUCIBILITY.md; reproducibility/; configs/; data/splits/*.json.

## Verified chain (table/figure/model → artifact)
- Every manuscript table generated from JSON outputs only (outputs/tables/*.md ← metrics/selective/brats JSONs) ✓; every figure from consolidated visualization/figures.py + research helpers reading JSON/NPZ (FIGURE_MANIFEST.md; research-panel session script residual noted honestly) ✓.
- Every model result → best.pt (22 local, hash-registered verification/evidence/env_models_checkpoints.json, strict-load verified incl. clean venv) ✓.
- Manifests: BRISC cluster split JSON (3,311 clusters) + BraTS manifests tracked ✓; seeds in run_info.json ✓; configs YAML per arm ✓.
- Clean-env: fresh venv install→imports→32 tests→manifest→checkpoint-load→figure→DOCX all PASS this phase (CPU torch; bitwise GPU identity not expected — documented).

## Dependency control
requirements.txt (torch unpinned by design — CUDA/ROCm/CPU indexes differ; exact installed versions recorded in clean-env report: torch 2.15.0+cpu / tv 0.29.2+cpu; global torch 2.11+cu128). No lockfile (pip-tools) — noted as P3 improvement, versions documented per-test instead.

## Historical gaps (documented, never reconstructed as originals)
- 8/19 training histories droplet-only (best.pt + metrics local ✓).
- BraTS droplet-eval masks not persisted → local patch64 masks now saved (labelled recompute, not original) ✓.
- MC raw passes not persisted historically → --mc-passes export added + demo artifact ✓.
- Pretrained weight download requires network on target machine (documented).
