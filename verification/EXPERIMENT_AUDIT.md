# Experiment Audit

Evidence: `evidence/env_models_checkpoints.json` checkpoint registry (22 entries: path/size/SHA-256/epoch/val metric/load status), per-run `run_info.json` + `config_used.yaml` + `training_history.json` in `outputs/runs/*/`.

## Registry summary
- 19 BRISC runs (5 arms × seeds 42–44 for primaries; baselines seed42 except DenseNet-cls ×3) + 2 BraTS subset runs + 1 local BraTS smoke checkpoint (`brats_unet3d_s42`, local RTX3050 smoke — not a headline result).
- All best.pt load_ok=True on CPU audit load test. SHA-256 recorded per checkpoint in evidence JSON.
- Selection metric: validation macro-F1 (2D) / validation patch-Dice (BraTS) — `training/trainer.py` early stopping + best.pt saving; **test never used for selection** (evaluate.py is a separate post-training CLI; queue scripts eval only after training completes).
- Seeds: 42/43/44 primaries; single-seed baselines labelled as such everywhere (never presented as multi-seed).
- Optimizer/schedule: AdamW lr 3e-4 (2D) cosine, wd 1e-4, batch 32, ≤30 epochs, patience 7, AMP, grad-clip 1.0, grad-accumulation implemented correctly (zero-grad at window start; remainder stepped — verified in code + resume behaviour across two power-offs).
- Resume: exercised in practice Dec 10→11 (s43 concat/reliability resumed from last.pt with optimizer/scheduler/RNG) ✓.
- Curves: histories show no NaN/Inf; early val-F1 fluctuation (0.89→0.99) typical of fine-tuning with cosine decay; no suspicious perfect training metrics (val ≤0.99).
- Hardware per run: MI300X droplet for 19 BRISC + BraTS subset; local RTX3050 only for smokes/tests (run_info device fields).

## Protocol fairness
Identical split manifest, preprocessing, augmentation (train-only), epochs/batch/lr across arms (configs differ only in fusion/loss-weight/model flags as designed). Pretrained ImageNet weights for all encoder arms. Evaluation: same evaluate.py + metrics code for every arm (recomputation in METRIC_RECOMPUTATION.md used the same metrics module independently).

## Gaps
- cons_s44 prediction file not pulled locally (metrics.json present; probs on droplet) — recompute pending.
- BraTS runs: patch-level val Dice for selection; full-volume test Dice only at final eval ✓ correct order.
- No experiment-tracking server (MLflow absent by design); provenance via per-run config_used.yaml/run_info.json/training_history.json — sufficient for this scale.

## Update 2026-12-11 (second audit)
New experiments executed (MI300X, Dec 11): evaluate_proposed inference for 12 multitask runs + DenseNet-cls (clean+6 corruptions, val+test) → outputs/research_selective/*/ (*.npz signals, 178 files pulled local). Abstention/temperature fitted on validation-clean only (selective_study.py); corruption calibration in corruption_calibration.json. Checkpoint registry unchanged (no retraining; best.pt hashes spot-identical). cons_s44 predictions pulled → recompute now complete 19/19.
