# Section 11 — Training Infrastructure

Status: COMPLETE. Evidence: training/trainer.py, configs/*.yaml, outputs/runs/*/run_info.json + training_history.json (11/19 pulled; all best.pt local), tests/test_trainer_smoke.py.

Verified:
- Loops: multitask/cls-only/BraTS trainers; AdamW + cosine schedule; AMP (device-type aware); grad-clip 1.0; gradient accumulation FIXED during project (zero-grad at window start, remainder stepped — predecessor bug; smoke test with accum=2 locks it).
- Early stopping patience 7 on VALIDATION macro-F1; best.pt by validation only; test via separate CLI post-training ✓.
- Seeds: set_seed (random/np/torch/cuda), cudnn deterministic default; DataLoader generator seeded; worker_init_fn reseeds. GPU atomics nondeterminism across devices documented.
- Checkpoint resume restores model/optimizer/scheduler/scaler/RNG (exercised over droplet power-offs); smoke-checkpoint contamination fixed via _smoke suffix.
- Experiment records: run_info.json captures config/seed/model/dataset per run; histories pulled for 11/19 (remaining 8 droplet-only logs — regenerable, non-critical, noted); checkpoint hashes in verification/evidence/env_models_checkpoints.json (spot re-verified identical).
- Device selection: auto cuda/rocm/cpu; clean-venv CPU torch verified this phase (32 tests).
- Logging: per-epoch JSON histories + console logs on droplet (pulled subset).

Reproducibility problems fixed historically: grad-accum zero_grad, MC BN-eval, smoke resume contamination, shot-noise generator, motion-blur kernel — each regression-tested (Section 17).
Gap: no experiment-tracking server (MLflow/W&B) — JSON-on-disk is the record; adequate + preserved.
