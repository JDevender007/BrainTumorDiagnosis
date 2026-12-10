# Experiment Commands

```bash
# --- BRISC proposed model + ablations (E02-E05) ---
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion reliability
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion concat
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion attention
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion reliability --consistency-weight 0.5
python -m experiments.run --config configs/brisc_multitask.yaml --seed 42 --fusion reliability --reliability-weight 0.5

# --- Classification baselines (E01) ---
python -m experiments.run --config configs/brisc_baselines.yaml --backbone densenet121 --seed 42
python -m experiments.run --config configs/brisc_baselines.yaml --backbone resnet50 --seed 42
python -m experiments.run --config configs/brisc_baselines.yaml --backbone efficientnet_v2_s --seed 42
python -m experiments.run --config configs/brisc_baselines.yaml --backbone convnext_tiny --seed 42
python -m experiments.run --config configs/brisc_baselines.yaml --backbone swin_t --seed 42

# --- Evaluation (val for selection checks; official_test ONCE per final config) ---
python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt --config outputs/runs/<run>/config_used.yaml --split val
python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt --config outputs/runs/<run>/config_used.yaml --split official_test
python -m evaluation.evaluate --checkpoint outputs/runs/<run>/best.pt --config outputs/runs/<run>/config_used.yaml --split official_test --robustness
python -m evaluation.evaluate --checkpoints outputs/runs/<s42>/best.pt outputs/runs/<s43>/best.pt outputs/runs/<s44>/best.pt --config configs/brisc_multitask.yaml --split official_test --ensemble --temperature-from-val

# --- BraTS 3D (E07) ---
python -m experiments.run_brats --config configs/brats_seg.yaml --seed 42
python -m experiments.run_brats --config configs/brats_seg.yaml --seed 42 --modality-dropout-p 0.3
python -m evaluation.brats_eval --checkpoint outputs/runs/<brats-run>/best.pt --split test --modality-ablation

# --- Figures/tables ---
python -m visualization.figures --runs outputs/runs --out outputs/figures --pred-npz outputs/runs/<run>/eval_official_test/predictions.npz

# --- Tests ---
python -m pytest tests -q
```

On the AMD droplet, prefix all python commands with
`docker exec -w /shared-docker/brain-tumor rocm`.
