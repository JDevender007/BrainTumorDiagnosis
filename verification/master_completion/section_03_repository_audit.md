# Section 3 — Repository Preservation & Full Technical Audit

Status: COMPLETE. Evidence: BASELINE_2026-12-11.md; git bundle verify OK; 32 tests pass (global + clean venv).

## Inventory (2026-12-11)
- Branch research/novelty-development @ ee58679 at baseline; tree clean except untracked backup/.
- Top-level: configs, data (gitignored), datasets, models, losses, training, metrics, evaluation, experiments, visualization, tests, manuscript, literature, reproducibility, supplementary, verification, novelty_development, research_audit, compute, docs, outputs (gitignored), backup (untracked bundles).
- outputs/runs: 22 run dirs, 22 best.pt (19 BRISC + 2 BraTS-subset + 1 smoke). EXPERIMENT_COVERAGE_MATRIX.csv generated.

## Checks
- Broken/circular imports: none (full suite imports all modules; clean-venv imports pass).
- Hardcoded paths: ops scripts reference droplet IP (documented LOW in CODE_QUALITY_FINAL); research code repo-relative via configs.
- Secrets: tracked-file scan clean; keys outside repo + gitignored.
- Unused/dead: predecessor modules deleted with old project by owner instruction (archived); train_proposed delegating wrapper documented.
- Duplication: outputs/pullback checkpoint copies (2.68 GB) — deletion pending owner approval (STORAGE_CLEANUP_REPORT), NOT deleted.
- Backup: backup/final_development/repo_3f62c53.bundle verify OK (5,425,545 bytes); contents = repo state at 3f62c53 (pre-final-development head) — corresponds to intended snapshot; newer commits ee58679 etc. are in git history itself.

## Issues found this phase (fixed)
- hd95/ASSD 2D spacing-rank RuntimeError (fixed by normalizing spacing to ndim; test-locked).
- Generalized Dice absent-class weight degeneracy (fixed: GT-absent classes excluded; test-locked).
See Section 14/9.
