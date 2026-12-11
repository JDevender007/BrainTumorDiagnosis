# Section 17 — Testing & Quality Assurance

Status: COMPLETE. Evidence: TEST_EXECUTION_REPORT.md (Part IV) + this file.

## Suites executed (actual outputs this phase)
| Env | Command | Result |
|---|---|---|
| Global py3.13 CUDA | python -m pytest tests -q -p no:cacheprovider | **32 passed** (27 original + 5 new gap tests) |
| Clean venv D:\bt_clean_env_test (CPU torch 2.15.0+cpu, tv 0.29.2+cpu) | D:\bt_clean_env_test\Scripts\python.exe -m pytest tests -q | **32 passed, 1 warning** |
| Baseline (pre-change) | same global | 27 passed |

## Coverage map
Dataset/corruption determinism ×10 (regression: motion-blur kernel, shot-noise gen) · models all fusions/backbones fwd/bwd · MC BN-eval · losses (DiceBCE empty, presence cons, multitask components, **Generalized Dice NEW**) · metrics (known values, **ASSD/HD95-spacing NEW**) · trainer smoke (tiny e2e, accum=2) · research (signals shapes/ranges, abstention monotonicity, checkpoint roundtrip strict, seed determinism) · **ViT forward contract NEW · GC++/IG/occlusion shapes NEW · DeLong known-cases NEW**.

## Bugs found by new tests (fixed, not weakened)
1. hd95/ASSD spacing rank>ndim RuntimeError on 2D → rank-normalize (test analytic 0.5 shift).
2. Generalized Dice weight degeneracy for GT-absent classes → exclude absent classes (documented Sudre variant).
3. Test-bound correction (ASSD analytic=0.5, was >0.5 strict) — value verified independently, bound corrected.

No tests removed/weakened to pass. Linter: none configured (not claimed). Figure/manuscript generation in clean venv: PASS (prior phase battery + new tests import all modules).
Files added: tests/test_master_completion_gaps.py (5 tests).
