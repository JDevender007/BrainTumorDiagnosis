# Section 13 — Experimental Design (coverage matrix)

Status: PARTIAL (Group E domain generalization absent — no external dataset; synthetics never substituted).

Machine-readable: EXPERIMENT_COVERAGE_MATRIX.csv (22 runs: best.pt + official metrics presence).

| Group | Coverage | Evidence | Limits |
|---|---|---|---|
| A Classification | 12 multitask (4 arms×3) + DenseNet-cls×3 + ResNet/EffNet/ConvNeXt/Swin s42 = 19 runs | metrics.json ×19 recompute exact | single-seed baselines labelled |
| B Segmentation | BRISC seg in multitask (Dice .851–.860); BraTS subset24 ×2 arms | per_sample_dice; brats_eval_test.json; local masks | BraTS test n=4 |
| C Missing modality | BraTS: full + zero/one-modality ablations (stored); MDP training arm | zero-T2F .680 (MDP) vs .529 (STD) | subset only; not all 15 combos claimed — only evaluated configs in JSON |
| D Corruption robustness | 30-cell grid (10 types×3 sev) ×9 groups seed42 + research selective sev-2 ×6 types | outputs/selective/*.json MRRS exact | synthetic only |
| E Domain generalization | NONE — no external-site/scanner dataset executed | — | BLOCKED: needs external data+licence+approval; manuscript claims none |
| F Calibration | ECE15/adaptive/classwise + temp scaling, clean + corrupted | corruption_calibration.json | collapse under corruption reported |
| G Selective prediction | risk-coverage/AURC/thresholds val-fitted; disagreement study | selective_results.json (H-D falsified) | MC raw passes historical gap (export added) |
| H Ablations | fusion (4), consistency on/off, MDP on/off, ensemble/temp/MC | tables/* | — |
| I Multi-seed | primary arms ×3 seeds; baselines s42 only (labelled) | means±SD | — |
| J Efficiency | params/inference ms/ckpt MB | outputs/figures/efficiency.json | batch1 RTX3050 local |

New lightweight evals this phase: ASSD from saved BraTS masks; DeLong tumor-vs-not; Grad-CAM++ faithfulness n=24 (evidence/master_evidence.json, gradcampp_faithfulness.json). No new training.
