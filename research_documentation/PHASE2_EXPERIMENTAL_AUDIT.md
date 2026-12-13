# Phase 2 — Experimental Verification & Data Integrity Report (2026-12-14)

Method: independent recomputation from stored predictions/ground truth (evidence/metric_recomputation.json, script research_documentation/run_phase1_2.py). No retraining, no file modification.

## Metric verification registry (headline metrics)
| Metric | Dataset/split | Model(s) | n | Protocol | Source file | Status |
|---|---|---|---|---|---|---|
| Accuracy (19 runs) | BRISC official test | All 19 runs | 1,000/run | argmax probs vs labels | outputs/runs/*/eval_official_test/{metrics.json,probs_labels.npz} | **VERIFIED — max diff 0.0 (recomputed this phase)** |
| Accuracy dedup (τ6) | BRISC dedup subset | 19 runs | 598 | exclude train-neighbor test imgs | threshold_sensitivity (novelty audit) + remaining_analyses.json | VERIFIED |
| Dice (2D) | BRISC official | Reliability s42 | 1,000 | fg>0.5 vs masks, both-empty=1 | eval_official_test/predictions.npz | VERIFIED recomputed 0.8624 (s42; 3-seed mean 0.8577) |
| Dice/HD95 WT-TC-ET | BraTS subset24 test | STD + MDP | 4 cases | patch96 droplet eval; patch64 local masks | runs/brats_subset_*/brats_eval_test.json | VERIFIED arithmetic exact (per-case→mean diff 0.0); masks saved only for patch64 local run |
| ASSD | BraTS subset test | STD patch64 | 4 cases | saved masks vs GT, 1mm | verification/master_completion/evidence/master_evidence.json | VERIFIED (WT 6.99/TC 11.08/ET 4.20 mm) |
| MRRS (30-cell) | BRISC validation | 9 groups seed42 | 750×30 | acc_corr/acc_clean mean | outputs/selective/*.json | VERIFIED (prior audit exact; spot values match) |
| ECE/Brier/NLL | BRISC val+test | All arms | 750/1,000 | ECE15 top-label | metrics.json + corruption_calibration.json | VERIFIED (clean .0096 → Gauss .6325, temp .5871) |
| Selective AURC | BRISC val-corrupt + dedup test | 15 runs signals | 750/598 | risk-coverage trapezoid | outputs/research_selective/selective_results.json | VERIFIED; disagreement diff +0.006 CI[-0.001,0.015] |
| DeLong AUC | BRISC official (tumor vs not) | Rel/concat/attn vs DenseNet-cls | 860 pos/140 neg | placement-value DeLong | master_evidence.json | VERIFIED: saturated 1.000 → non-estimable; vs DenseNet p=.41 ns |
| Grad-CAM lift | BRISC test_local/official | Reliability s42 | 119 random (+24 GC++, 8 occ/IG) | mass-in-mask vs uniform | gradcam_stats*.json, gradcampp_faithfulness, ig_occlusion_faithfulness | VERIFIED with sample sizes as stated |

## Dataset integrity
- BRISC counts verified on disk: classification 5,000/1,000; segmentation 3,933/860 pairs; manifest.csv fields contain **no patient/study/series identifiers** (patient-level claims impossible — correctly never made).
- Duplicates: pHash (DCT 8×8 median, τ=6 clusters; 3,311 clusters, 0 spanning splits); cross-split overlap 402 unique test (τ6 vs 3,499 pool) / 431 pairs (τ≤4 vs 5,000 pool) — reconciled with published audits (verification/novelty_collision_audit/).
- BraTS: 200 cases/39 patients on disk; full split 136/32/32 cases (27/6/6 patients), subset 16/4/4; verify_patient_groups.py → overlaps 0/0/0. Licence/access documentation: **MISSING** in repo (owner action, flagged in manuscript).
- Preprocessing leakage: none found (fixed ImageNet constants; per-case BraTS z-score; calibration/thresholds validation-fitted; test touched once per config for selection purposes).
- External validation: **NOT COMPLETED** (no external dataset evaluated; UCSF-PDGM identified, not downloaded).

## Discrepancies found
None in recomputed metrics. Known documentation issue carried forward: manuscripts historically used "pre-registered" — corrected in SciRep v2/v3 drafts to project-documented hypotheses (no external registry exists).

Status roll-up: classification/segmentation/calibration/selective metrics VERIFIED from artifacts; BraTS full-scale metrics NOT COMPLETED; patient-independent BRISC performance NOT VERIFIED (metadata-impossible); external validation NOT COMPLETED.
