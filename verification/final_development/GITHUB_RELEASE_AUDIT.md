# GitHub Release Audit (Phase 8/9 — prepared, NOT pushed)

## Current git state (verified 2026-12-11)
- Branch: research/novelty-development @ 7459b79 (+ final-development commits this session); working tree clean except intentionally-uncommitted `backup/` (bundles).
- Remotes: **none configured** (`git remote -v` empty) — push requires owner to provide/create GitHub repo first.
- Tracked files: 185+ (code, configs, docs, manifests, manuscript, figures). Largest tracked file: final PDF 3.5 MB (< GitHub 100 MB/file ✓). No datasets/checkpoints tracked (.gitignore: data/raw, data/external, *.pt, outputs/) ✓ verified via git ls-files scan.
- Secrets scan: regex sweep of tracked files found none (droplet IP appears only in ops scripts/docs as operational metadata — remove/parameterize before public push if desired; SSH private key is outside repo and gitignored patterns cover key material).

## Proposed release (awaiting owner approval)
- Tag: `v1.0.0-research-release` (proposed, NOT created yet in this phase — create on owner approval after final commit review)
- Release notes draft:
  - Clean-slate BRISC paired multitask benchmark (19 runs, 3 seeds primaries) with cluster-grouped splits
  - Reliability-gate + consistency + disagreement-selective hypotheses tested and falsified (negative results preserved)
  - BraTS subset24 standard vs modality-dropout ablation
  - Leakage quantification (40.2% official-test overlap) + dedup metrics all arms
  - Full verification trail (verification/, novelty_development/) + 27 tests passing (global + clean venv)
- Exact push sequence (after owner creates/configures remote `origin`):
  ```
  git remote add origin <OWNER_GITHUB_URL>
  git push -u origin research/novelty-development
  git tag v1.0.0-research-release && git push origin v1.0.0-research-release
  ```
  (No force-push; no history rewrite.)
- Pre-push checklist: review diffs per commit, confirm backup/ excluded, confirm no data/checkpoints staged (gitignored ✓), run tests (done: 27 pass ×2 envs).

Status: **PREPARED, NOT PUSHED** per instructions.
