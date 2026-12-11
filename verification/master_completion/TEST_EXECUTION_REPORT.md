# Test Execution Report (Master Completion phase)

Date: 2026-12-11 · Host: ASUS ROG Strix G17, Ryzen 7 6800HS, RTX 3050 4GB, Windows, Python 3.13.

| # | Environment | Command | Outcome |
|---|---|---|---|
|1|Global (baseline, pre-change)|python -m pytest tests -q -p no:cacheprovider|**27 passed** (24.6s)|
|2|Global (new gap tests only)|python -m pytest tests/test_master_completion_gaps.py -q|2 failed initially (ASSD spacing-rank bug + GDice absent-class) → fixed → **5 passed**|
|3|Global (final)|python -m pytest tests -q -p no:cacheprovider|**32 passed** (28.2s)|
|4|Clean venv D:\bt_clean_env_test (torch 2.15.0+cpu, tv 0.29.2+cpu)|…\python.exe -m pytest tests/test_master_completion_gaps.py -q|**5 passed**|
|5|Clean venv (final full)|…\python.exe -m pytest tests -q -p no:cacheprovider|**32 passed, 1 warning** (18.5s)|

New tests: ASSD identical/shifted(analytic 0.5)/one-empty; Generalized Dice perfect/absent-class/range; ViT forward contract; GC++/IG/occlusion shapes+mass; DeLong separated p<0.05 + identical degenerate.
Failures encountered & resolved (not hidden): HD95/ASSD spacing RuntimeError on 2D (fixed rank-normalize); GDice weight degeneracy (fixed exclude GT-absent); test bound 0.5→ corrected to analytic value.
No existing tests weakened/removed. $0 compute (local).
