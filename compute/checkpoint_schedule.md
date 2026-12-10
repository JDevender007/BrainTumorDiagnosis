# Checkpoint Schedule

- Every run writes `best.pt` (val-selected) + `last.pt` (resumable, with
  optimizer/scheduler/RNG) under `outputs/runs/<run>/` on the droplet
  (`/shared-docker/brain-tumor/outputs/runs/`).
- After each run completes, `best.pt` + `training_history.json` +
  `config_used.yaml` + eval metrics are pulled to local
  `D:\BrainTumorDiagnosis\outputs\runs\` before the droplet is shut down.
- Smoke runs always use a `_smoke` name suffix and are never resumed by real runs.
- Budget check before starting any new droplet session: read
  `compute/gpu_budget.json`, confirm remaining credit in the AMD console
  Billing page, estimate hours × $1.99, keep ≥$10 reserve.
