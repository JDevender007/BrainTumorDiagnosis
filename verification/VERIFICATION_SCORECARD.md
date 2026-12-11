# Verification Scorecard

Status: PASS / PARTIAL / FAIL / NOT VERIFIED / N/A. Severity: CRITICAL/HIGH/MEDIUM/LOW.

| # | Category | Status | Severity | Evidence | Next action |
|---|---|---|---|---|---|
| 1 | Repo integrity & git | PASS | LOW | `evidence/inventory.json` (HEAD dfd8bd4, clean, 104 tracked) | Push to remote (owner) |
| 2 | Codebase map / entry points | PASS | LOW | inventory.json: 12 entry points, CLI --help all OK | — |
| 3 | Hardcoded paths/secrets | PASS | LOW | grep: only droplet IP in compute/repro scripts; 0 secret-like; 0 TODO | Parameterize droplet IP (optional) |
| 4 | Local environment | PARTIAL | MEDIUM | env_models_checkpoints.json: py3.13.14, torch2.11+cu128; monai/timm/albumentations absent & unused | Clean-env rerun before submission |
| 5 | Unit tests | PASS | LOW | pytest 14 passed (audit run) | — |
| 6 | Smoke fwd/bwd/save/load | PASS | LOW | model probes all finite-grad; 22/22 checkpoints load | — |
| 7 | BRISC provenance/license | PARTIAL | MEDIUM | Sci Data 2026 CC-BY (Crossref verified); counts recomputed | Record access date/source URL in DATASET_AUDIT |
| 8 | BraTS provenance/license | PARTIAL | MEDIUM | Labels match de Verdier 2024; local-copy licence/access undocumented in repo | Document BraTS access route/licence |
| 9 | Internal/Kaggle pools | PASS (excluded) | MEDIUM | Documented exclusion (overlap/provenance); not used in claims | Keep excluded |
| 10 | BRISC split integrity (train/val) | PASS | HIGH if mishandled | Cluster manifest: 0 clusters spanning splits (recomputed) | — |
| 11 | BRISC train↔test overlap | PARTIAL | HIGH | Recomputed: 402/1000 near-dup (40.2%), 61 exact pHash | Report dedup metrics (done s42; extend all) |
| 12 | Patient-level claims BRISC | PASS (none made) | CRITICAL if claimed | Manuscript/code never claim patient independence | Keep |
| 13 | BraTS patient split | PASS | LOW | Manifest recompute: 0 patient overlap (full + subset) | — |
| 14 | Preprocessing alignment | PASS | MEDIUM | datasets/brisc.py shared flip; QC overlays evidence/qc/*.png | — |
| 15 | Model implementations | PARTIAL | MEDIUM | Probes PASS for 5 encoders/multitask×3/UNet3D; ViT+SimCLR absent (documented) | State exclusions in manuscript (done) |
| 16 | Consistency loss math | PASS | MEDIUM | losses.py tumor_presence_consistency; unit tests agreement/disagreement | — |
| 17 | Training/selection protocol | PASS | HIGH if violated | trainer.py val-only selection; run_info/configs per run | — |
| 18 | Checkpoint registry | PASS | LOW | evidence/env_models_checkpoints.json: 22 ckpts, sha256, load_ok all | Pull cons_s44 probs (see 19) |
| 19 | Classification recompute | PARTIAL | HIGH | 18/19 exact (diff 0.0); cons_s44 predictions not local | Pull 1 file next droplet session |
| 20 | Segmentation recompute (BRISC) | PARTIAL | MEDIUM | s42 exact recompute; other arms stored-only | Recompute all from pulled fg (needs full npz pull) |
| 21 | BraTS metric arithmetic | PARTIAL | MEDIUM | Per-case→aggregate means verified; masks not saved | Save pred masks in future runs |
| 22 | Uncertainty/calibration | PARTIAL | MEDIUM | MRRS/ensemble/temp recompute exact; raw MC passes not persisted | Persist MC pass outputs next time |
| 23 | Explainability | PARTIAL | LOW | gradcam_stats.json n=59 lift 1.83×; first-59 not random | Larger/random subset if claiming more |
| 24 | Robustness protocol | PASS | MEDIUM | 30 cells; determinism fixed+tested; MRRS arithmetic exact | — |
| 25 | External validation | PARTIAL (not claimed) | HIGH if claimed | Dedup subset only; BraTS-Africa unavailable | Do not upgrade claim without data |
| 26 | Baseline fairness | PASS | MEDIUM | Same split/configs; seed counts documented per arm | — |
| 27 | Statistics | PASS | MEDIUM | 36 comparisons; spot McNemar exact (p=.3877) | — |
| 28 | Literature/novelty | PARTIAL | HIGH | 13 verified; 2 excluded [VERIFY]; C1 falsified honestly | Verify 2 citations pre-submission |
| 29 | AMD cloud | PARTIAL | MEDIUM | Verified Dec10–11 (MI300X, $1.99/h, ROCm ok); current balance NOT VERIFIED (logged out); droplet OFF verified | Manual billing check; destroy decision |
| 30 | Reproducibility | PARTIAL | MEDIUM | Commands exist & ran on 2 envs; clean rerun not done | Do clean-env dry run if time |
| 31 | Manuscript claims | PASS | HIGH if violated | Grep: no forbidden unsupported phrases; numbers trace to artifacts | Fix cover-letter author block |
| 32 | Storage hygiene | PARTIAL | LOW | Duplicated checkpoints (pullback tar 1.28GB + copies) | Delete pullback tar after verification |

Counts: PASS 19 · PARTIAL 11 · FAIL 0 · NOT VERIFIED 2 (sub-items: current AMD balance; cons_s44 recompute) · N/A 0 (excluded datasets counted as PASS-handling).
