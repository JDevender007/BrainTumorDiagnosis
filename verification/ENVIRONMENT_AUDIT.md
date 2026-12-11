# Environment Audit

Evidence: `evidence/env_models_checkpoints.json` (local), `reproducibility/amd_environment.md` (droplet, verified 2026-12-10/11).

## Local (audit machine)
- Python 3.13.14; torch 2.11.0+cu128; torchvision present; sklearn/scipy/pandas/numpy/Pillow/PyYAML/nibabel present (versions in evidence JSON); **monai, timm, albumentations, SimpleITK, cv2 absent and not imported by project code** (grep: no imports) — dependency declarations in `requirements.txt` correctly do not require them (listed as optional comments).
- GPU: NVIDIA RTX 3050 Laptop 4 GB (training of predecessor/small smokes only; main training on AMD).
- Tests: `python -m pytest tests -q -p no:cacheprovider` → **14 passed** in audit run (29 s). Includes tiny end-to-end training (CPU synthetic), fusion shapes, loss/metric unit tests, corruption determinism.
- Lint/type checks: none configured in repo (no ruff/flake8/mypy config) — NOT VERIFIED beyond compile/import. `python -m compileall`-equivalent AST parse of all modules passed during build audit (181 files at that time; current tree smaller).

## AMD droplet (historical, verified 2026-12-10/11)
- GPU: AMD Instinct MI300X VF (gfx942), 192 GB VRAM reported 191 GB usable; ROCm 10.2; container `rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0`; torch 2.15.0+rocm10.2.0, Python 3.14.4.
- Verified at the time: fwd/bwd, AMP autocast, checkpoint save/restore, 19 training runs + evals executed. Extra pip installs in container: scikit-learn 1.10.0, scipy 1.18.1, nibabel 5.5.0.
- CUDA-specific deps: none in code paths (torch.cuda API = HIP abstraction; verified working). `requirements.txt` pins no torch (installed per-hardware) ✓ correct approach.
- Current state: droplet **powered OFF** (verified by SSH timeout + console Offline at last check 2026-12-11). Current credit balance NOT re-verified in this audit (browser logged out) — last verified 2026-12-11 morning: $86.75 available, expiry 2026-12-28, before that day's ~1.8 h session (≈$3.6 on-time + reservation while off).

## Determinism
`training.trainer.set_seed` seeds random/numpy/torch/cuda-all; cudnn deterministic on by default. Known nondeterminism: ROCm/CUDA atomics in convolutions (bitwise reproducibility across devices not guaranteed — documented), DataLoader worker augmentation uses per-sample seeded RNG in BRISC loader (worker-count independent). Shot-noise corruption was nondeterministic (missing generator) — **fixed and test-verified during this project; selective results were generated after the fix.**

## Clean-environment verdict
PARTIAL: documented commands were executed successfully on two real environments, but a from-scratch clean install was not repeated during this audit. Exact setup: `reproducibility/installation_commands.sh`.

## Update 2026-12-11 (second audit)
Local env unchanged (py3.13.14, torch2.11+cu128, RTX3050). Test suite now **27 passed** (14 prior + 13 research). Droplet session Dec 11 re-verified ROCm/torch (MI300X, 2.15+rocm10.2, fwd/bwd/AMP) then gracefully powered off (SSH poweroff exit 0; console Offline + SSH timeout double-verified this audit). Balance verified live: $85.41 available, expiry Dec 28 2026. Clean-env reinstall still not executed (PARTIAL stands).
