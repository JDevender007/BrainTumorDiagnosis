# Phase 1 — Project Inventory & Technical Understanding (2026-12-14, read-only)

Location: D:\Projects\BrainTumorDiagnosis · Branch research/novelty-development @ d520d6a · 358 tracked files · 36 tests passing (verified Dec 11–13; re-run scheduled Phase 8).

## Directory structure (actual, verified by script → evidence/inventory.json)
| Area | Contents | Role in pipeline |
|---|---|---|
| datasets/ (6 py) | brisc.py (paired loader), brats.py (NIfTI, patient manifest builder), corruptions.py (10 types), phash.py (DCT pHash + union-find) | Data ingestion + leakage tooling |
| models/ (14 py) | encoders.py (DenseNet/ResNet/EfficientNet/ConvNeXt/Swin), multitask.py (ReliabilityGatedMultiTaskNet), fusion.py, heads.py (UNet decoder/TumorPool), unet3d.py, baselines.py (+ViT untrained), research/ (CUGE, selective, uncertainty, reliability estimator) | Architectures |
| training/ (2 py) | trainer.py (AdamW/cosine/AMP/grad-accum/clip/early-stop/resume) | Training |
| evaluation/ (14 py) | evaluate.py, brats_eval.py (mask export), robustness.py, selective_eval.py, uncertainty.py, statistics.py (bootstrap/McNemar/Holm/DeLong), explainability.py (Grad-CAM/GC++/IG/occlusion), research/ (calibration, statistical_tests) | Evaluation |
| experiments/ (12 py) | run.py, run_brats.py, research/ (evaluate_proposed/selective study), architecture_development/ (CUGE feasibility+medium) | Experiment drivers |
| losses/ (4 py) | losses.py (CE/focal/DiceBCE/DiceCE/GDice/presence-consistency/multitask total), research/ (proposed losses) | Objectives |
| metrics/ (2 py) | metrics.py (classification suite, Dice/IoU/HD95/ASSD, ECE/Brier/NLL, risk-coverage) | Metrics |
| visualization/ (7 py) | figures.py (consolidated fig generators), research/ | Figures |
| configs/ (8 yaml) | brisc_multitask, brisc_cls baselines, brats_seg, brats_subset, brats_seg_parallel | Reproducible configs |
| tests/ (14 py, 36 tests) | models/losses/metrics/corruptions/trainer smoke/research/master-gap/CUGE | QA |
| manuscript/ | final/ (md/docx/pdf), tmi/, tmi_refbased/ (v1/v2/v3 + IEEE builder), scientific_reports/ | Drafts (all preserved) |
| reports/ (12 md) | Master R&D phase reports | Prior programme record |
| verification/ (125 md) | final_development/, journal_submission/, novelty_collision_audit/, tmi_preparation/, master_completion/, evidence/ | Audit trail |
| literature/ | references.bib (36 entries), matrix, related work | Scholarship |
| data/ (gitignored) | external/brisc2025 (6000 imgs, 4793 seg pairs), raw/BraTS2024 (200 cases/39 patients), splits/ manifests | Data (never tracked) |
| outputs/ (gitignored) | runs/ (22 dirs, 22 best.pt), selective/, research_selective/ (184 signal files), tables/, figures/ (18 PDF+PNG pairs) | Results |

## Technical understanding (actual implementation, not intentions)
- **2D pipeline:** paired BRISC loader (mask-aligned flips, ≥128 threshold, fixed ImageNet norm) → shared encoder → U-Net decoder → predicted-mask tumor pooling → fusion (concat/attention/reliability/consistency) → classifier. Official test touched once per config; selection on cluster-held-out validation.
- **3D pipeline:** separate UNet3D, per-case z-score, patch training, sliding-window eval, mask export flag.
- **Evaluation stack is unusually complete:** full classification suite, Dice/IoU/HD95/ASSD, calibration (ECE/adaptive/classwise/temp), selective (AURC/conformal/threshold sensitivity), 30-cell corruption grid, paired stats with Holm + DeLong, Grad-CAM faithfulness.
- **Negative results are first-class records:** reliability gate (MRRS .743), consistency (p=1.0), disagreement abstention (CI incl. 0), CUGE medium protocol (vs no-exchange ablation) — all preserved in outputs + reports.
- **Dependencies:** Python 3.13; torch CUDA local / ROCm droplet (destroyed; rebuild documented); lockfile in verification/journal_submission/requirements-lock.txt (clean-venv CPU freeze). No per-project venv (shared env policy).

## Known gaps at inventory (carried to Phase 2/3)
No patient IDs in BRISC (metadata-verified); BraTS full run pending cloud capacity; no external validation; author block placeholders; IEEE template typesetting is ReportLab-based (no LaTeX on machine).
