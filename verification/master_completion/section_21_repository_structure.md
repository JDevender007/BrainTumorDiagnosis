# Section 21 — Repository Structure

Status: COMPLETE (actual structure audited; established paths preserved; no template-imitation dirs created).

## Actual vs intended modular organization
| Intended | Actual | Notes |
|---|---|---|
| configs | configs/*.yaml (+research/) | ✓ |
| data | data/ (gitignored) + data/splits manifests tracked | ✓ no data in git |
| datasets | datasets/ | ✓ |
| models | models/ (+research/) | ✓ |
| training | training/ | ✓ |
| evaluation | evaluation/ (+research/) | ✓ explainability here (evaluation/explainability.py) |
| experiments | experiments/ (+research/) | ✓ |
| explainability (top) | NOT a top-level dir — inside evaluation/ | preserved (moving would break imports/repro) |
| visualization | visualization/ (figures.py, research/) | ✓ |
| research (top) | novelty_development/ + research_audit/ (docs) ; code in */research subpkgs | preserved |
| checkpoints | outputs/runs/*/best.pt (gitignored) | ✓ |
| outputs | outputs/ (gitignored) | ✓ |
| tests | tests/ (+research/) | ✓ 32 tests |
| scripts | compute/*.cmd, reproducibility/*.ps1|sh (ops) | dispersed by function, documented |
| reproducibility | reproducibility/ | ✓ |
| manuscript | manuscript/ (+final/, figures/) | ✓ |

README accuracy: setup/train/eval/figure commands match CLIs (spot-checked; droplet IP in ops scripts = documented LOW). .gitignore excludes data/checkpoints/keys ✓. Largest tracked file 3.5 MB ✓ GitHub-safe.
No empty dirs created; no modules duplicated; no moves (would break reproducibility paths).
