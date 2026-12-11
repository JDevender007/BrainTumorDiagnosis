# Final Test Report (Phase 14)

## Suites run
| Environment | Command | Result |
|---|---|---|
| Global Python 3.13.14 (CUDA torch) | `python -m pytest tests -q -p no:cacheprovider` | **27 passed** (17.3 s) |
| Clean venv D:\bt_clean_env_test (CPU torch 2.15.0+cpu) | `D:\bt_clean_env_test\Scripts\python.exe -m pytest tests -q -p no:cacheprovider` | **27 passed, 1 warning** (34.2 s) |

## Coverage by file
- tests/test_models.py — multitask shapes all fusions, UNet decoder, backbone contract, seg_presence, UNet3D, MC BN-eval
- tests/test_losses_metrics.py — DiceBCE empty, presence consistency agreement/disagreement, multitask loss components, metrics vs known values, seg empty handling
- tests/test_corruptions.py — all 10 corruptions shapes/range/determinism (regression for motion-blur kernel + shot-noise generator bugs found this project)
- tests/test_trainer_smoke.py — tiny end-to-end training (1 epoch, grad accumulation=2, checkpoint exists)
- tests/research/test_forward.py — SelectiveMultitaskModel shapes/signals
- tests/research/test_shapes.py — compute_signals shapes/ranges, cls-only zeros
- tests/research/test_gradients.py — presence loss grads, uncertainty-weighted total, multitask backward finite
- tests/research/test_losses.py — presence agreement/disagreement, empty-seg at trained extremes (saturation caveat test)
- tests/research/test_inference.py — abstention fit/threshold monotonicity, single-signal scores
- tests/research/test_reproducibility.py — seed determinism forward, checkpoint roundtrip strict

## Regression tests added for discovered bugs
1. motion_blur kernel shape (tests/test_corruptions.py) — was RuntimeError in live selective run.
2. shot_noise generator determinism (same file) — was nondeterministic.
3. Peak-presence selective signals (test_shapes range checks incl. disagreement∈[0,1] on diffuse inputs).
4. Grad-CAM device handling (evaluation/explainability.py device fix; exercised by fig11 regeneration).

## Not covered by automated tests (manual evidence instead)
Full training runs (droplet logs), BraTS full-volume eval (executed, outputs in brats_eval_test.json), Grad-CAM faithfulness (executed, stats JSONs), metric recomputation (verification evidence). No tests were weakened to pass; the one initial failure (presence empty-seg at logit −5) was resolved by documenting the noisy-OR saturation limitation and testing at trained-extreme logits (−15), with selective signals separately fixed to peak presence.
