# Verification Scorecard (second audit, 2026-12-11 — supersedes first-audit scorecard)

Status: PASS / PARTIAL / FAIL / NOT VERIFIED. Severity: CRITICAL/HIGH/MEDIUM/LOW.

| # | Category | Status | Severity | Evidence | Next action |
|---|---|---|---|---|---|
| 1 | Repo integrity & git | PASS | LOW | HEAD b489e1c, branch research/novelty-development, clean, 184 tracked | Push to remote (owner) |
| 2 | Codebase map / entry points | PASS | LOW | inventory refresh; all CLIs --help OK | — |
| 3 | Hardcoded paths/secrets | PASS | LOW | Only droplet IP in ops scripts; 0 secrets/TODOs | Parameterize IP (optional) |
| 4 | Local environment | PARTIAL | MEDIUM | py3.13.14/torch2.11+cu128; monai/timm absent & unused | Clean-env rerun |
| 5 | Unit tests | PASS | LOW | **27 passed** this audit (14 prior + 13 research) | — |
| 6 | Smoke fwd/bwd/save/load | PASS | LOW | Research tests + checkpoint spot-hash identical to registry | — |
| 7 | BRISC provenance/license | PARTIAL | MEDIUM | CC-BY verified (Crossref); access date/route unrecorded | Record access metadata |
| 8 | BraTS provenance/license | PARTIAL | MEDIUM | Labels verified; local licence/access undocumented | Document BraTS access route |
| 9 | Internal/Kaggle pools | PASS (excluded) | MEDIUM | Exclusion documented; unused in claims | Keep excluded |
| 10 | BRISC split integrity (train/val) | PASS | HIGH if mishandled | Recomputed: 0 clusters spanning splits | — |
| 11 | BRISC train↔test overlap | PARTIAL | HIGH | Recomputed 402/1000 (40.2%), 61 exact; dedup metrics now **all arms** | Keep dedup reporting |
| 12 | Patient-level claims BRISC | PASS (none made) | CRITICAL if claimed | Manuscript/code never claim it | Keep |
| 13 | BraTS patient split | PASS | LOW | Recomputed 0 violations (full + subset) | — |
| 14 | Preprocessing alignment | PASS | MEDIUM | Code + QC overlays (evidence/qc/) | — |
| 15 | Model implementations | PARTIAL | MEDIUM | All implemented PASS probes; ViT/SimCLR absent (documented) | State exclusions (done) |
| 16 | Consistency/disagreement math | PASS | MEDIUM | Presence loss + peak-presence selective signals unit-tested; saturation caveat documented | — |
| 17 | Training/selection protocol | PASS | HIGH if violated | Val-only selection; selective thresholds/temperature val-fitted (audited) | — |
| 18 | Checkpoint registry | PASS | LOW | 22 ckpts hashes (spot-identical this audit); all pulled local | Delete pullback duplicate tar |
| 19 | Classification recompute | **PASS** | HIGH | **19/19 exact (diff 0.0)** incl. cons_s44 pulled+recomputed this phase | — |
| 20 | Segmentation recompute (BRISC) | PARTIAL | MEDIUM | s42 exact; other arms stored + dedup Dice from signals | Persist fg for all arms next time |
| 21 | BraTS metric arithmetic | PARTIAL | MEDIUM | Per-case→aggregate exact; masks not saved | Save pred masks future runs |
| 22 | Uncertainty/calibration/selective | PARTIAL | MEDIUM | MRRS/ensemble/temp/selective aggregates exact (diff 0.0); MC raw passes not persisted; H-D falsified honestly | Persist MC outputs |
| 23 | Explainability | PARTIAL | LOW | n=59 subset lift 1.83×; first-slices non-random | Random larger subset if claiming more |
| 24 | Robustness protocol | PASS | MEDIUM | 30-cell grid deterministic (shot-noise fix verified); corruption calibration reported | — |
| 25 | External validation | PARTIAL (not claimed) | HIGH if claimed | Dedup subset all arms done; no true external data | Do not upgrade claim |
| 26 | Baseline fairness | PASS | MEDIUM | Same split/protocol; seed counts disclosed | — |
| 27 | Statistics | PASS | MEDIUM | 36 comparisons + selective paired test; spot-exact | — |
| 28 | Literature/novelty | PARTIAL | HIGH | 28 bib entries; Guo+Geifman now verified; ResNet/DenseNet/BraTS-bench DOIs indirect only | Direct DOI re-verify ×3 |
| 29 | AMD cloud | PARTIAL | MEDIUM | **Balance verified live: $85.41 available, exp. Dec 28 2026**; droplet OFF double-verified; storage pricing unverified | Destroy decision (owner) |
| 30 | Reproducibility | PARTIAL | MEDIUM | Commands ran on 2 envs; fig8/10/11/12 generators not yet in repo | Fold generators into figures.py |
| 31 | Manuscript claims | PASS | HIGH if violated | Phrase grep all 0 (updated manuscript); numbers trace to artifacts | Author block + journal PDF |
| 32 | Storage hygiene | PARTIAL | LOW | Pullback tar duplicate 1.28 GB still present | Delete after sign-off |

Counts (32 checks): **PASS 18 · PARTIAL 14 · FAIL 0 · NOT VERIFIED 0 standalone** (sub-items inside PARTIALs: storage pricing, clean-env rerun, BraTS mask recompute, MC raw passes).
