# Code Quality Final

Scope: tracked code (185 files). Checks: import consistency (all modules import in tests), hardcoded paths, dead code, duplication, error handling.

- **Structure:** layered packages (datasets/models/losses/training/metrics/evaluation/experiments/visualization + research subpackages). No circular imports observed (all entry CLIs import cleanly; tests import every research module).
- **Hardcoded paths:** research code uses repo-relative paths via configs; only ops scripts reference the droplet IP (compute/progress.cmd, reproducibility/*.ps1, amd_environment.md) — documented, LOW.
- **Secrets:** regex scan found 0 credential-like assignments in tracked files; private SSH key lives outside repo (~/.ssh) and .gitignore excludes *.pem/id_ed25519*/.env ✓.
- **TODO/FIXME:** 0 in tracked code/docs.
- **Duplication (known, accepted):** checkpoint copies in outputs/pullback/ (verification duplicate — see STORAGE_CLEANUP via CRITICAL_FIXES F5; deletion pending owner approval); session figure scripts exist as outputs (generators now consolidated in visualization/figures.py for fig1-3,6-12 + research figs in visualization/research/; fig8/10/11/12 session scripts superseded by consolidated functions this phase).
- **Unused dependencies:** requirements.txt lists only used packages (+ commented optionals monai/timm/SimpleITK/tensorboard explicitly not required). Environment.yml delegates to requirements.txt.
- **Error handling:** trainers fail loudly (no bare except swallowing in training loops; evaluate paths raise on missing checkpoints/manifests). One known silent-failure risk mitigated: selective_study wraps per-arm errors with printed skip (visible in logs).
- **Type hints/docstrings:** present on public APIs in core modules; research modules fully docstringed. No linter configured in repo (none claimed).
- **Dead code:** predecessor-era modules were deleted with the old project (by owner instruction, archived); current tree has no stub experiment runners except train_proposed delegating wrapper (documented opt-in).

Verdict: PASS with LOW hygiene items (ops-script IP, pullback duplicates pending owner-approved deletion).
