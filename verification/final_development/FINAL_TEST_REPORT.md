# Final Test Report (Phase 14)

Date: 2026-12-11 · Suites: global (CUDA) + clean venv (CPU) — **27 passed in both**.

| Environment | Command | Result |
|---|---|---|
| Global Python 3.13.14, torch 2.11+cu128, RTX 3050 | `python -m pytest tests -q -p no:cacheprovider` | **27 passed** |
| Clean venv D:\bt_clean_env_test, torch 2.15.0+cpu | `D:\bt_clean_env_test\Scripts\python.exe -m pytest tests -q -p no:cacheprovider` | **27 passed, 1 warning** |

Coverage: datasets (corruption determinism ×10 types), models (all fusions/encoders fwd/bwd, UNet3D), losses (presence consistency incl. empty-mask, Dice/BCE), metrics (known-value checks), trainer smoke (tiny end-to-end with grad-accumulation=2 + checkpoint), research modules (signals shapes/ranges, abstention fit/threshold monotonicity, checkpoint roundtrip strict, seed determinism). Regression tests added for bugs found this project: motion-blur kernel shape, shot-noise generator determinism, peak-presence range, Grad-CAM device handling.

Commands also verified this phase: evaluate_proposed on droplet (full runs), selective/corruption/ablation studies locally, brats_eval local recompute with saved masks, Grad-CAM random-120 locally, DOCX/PDF builds, figure regeneration via consolidated figures.py.

No test failures remain. Linter/type-checker: none configured in repo (not claimed).
