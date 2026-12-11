# Storage Cleanup Report (F5 — no deletions performed)

## Duplicated checkpoint archives (verified 2026-12-11)
| Path | Size | Contents |
|---|---|---|
| `outputs/pullback/checkpoints.tar.gz` | 1,288 MB | Tar of all 21 best.pt (pull-back transport archive) |
| `outputs/pullback/outputs/runs/*/best.pt` | 1,390 MB (21 files) | Extracted copies of every checkpoint |
| `outputs/runs/*/best.pt` | 1,396 MB (22 files incl. local BraTS smoke) | **Canonical local copies** (load-verified, hash-registered) |

Pairwise size equality pullback↔runs: **21/21 match**; spot SHA-256 identical (reliability s42 + pullback copy both = registry hash 59400537…d375). No unique files in pullback beyond runs/ copies (tar list = same 21 best.pt paths).

## Other large items (gitignored, retained intentionally)
- `data/` 45 GB (datasets — required locally; never commit/delete without owner approval)
- `outputs/research_selective/` signal npz ~10 MB; `outputs/pullback/parts/` 25×50 MB download parts (1.25 GB transport duplicates — deletable once tar verified extracted, which it is)
- Old-project archive `D:\BrainTumorDiagnosis_OldArchive\` 34 GB (owner-archived; out of repo scope)

## Reclaimable (pending explicit owner approval — NOT deleted)
- `outputs/pullback/` entire tree: **~2.68 GB** (tar + extracted copies + parts). Canonical checkpoints remain in `outputs/runs/`.
- Estimated after cleanup: local outputs drop from ~4.1 GB to ~1.4 GB (checkpoints) + metrics/signals.

## Recommendation
Approve deletion of `outputs/pullback/` only (keep `outputs/runs/` canonical copies + git bundles). No other deletions proposed.
