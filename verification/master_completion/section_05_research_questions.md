# Section 5 — Research Questions

Status: COMPLETE (reassessment with evidence). Evidence: outputs/selective/*.json, outputs/research_selective/selective_results.json, outputs/statistics/statistics.json, outputs/tables/*.

| # | Question | Experiments | Result | Stats | Final answer |
|---|---|---|---|---|---|
| RQ1 | Does multitask beat cls-only? | 12 multitask runs vs DenseNet-cls ×3 | acc .9857 vs .9770 (reliability arm) | paired p=0.0013 | YES for classification; Dice obtained as by-product |
| RQ2 | Does reliability gating beat concat/attention? | 3 fusion arms ×3 seeds + MRRS | gate near-constant; acc differences ns | Holm-corrected ns | NO — falsified |
| RQ3 | Does presence consistency help? | cons arm ×3 + corruption selective | neutral clean, worse SNR/AURC corrupted | paired tests ns/worse | NO benefit demonstrated |
| RQ4 | Which uncertainty signal selects best? | MC/entropy/ensemble/temp + disagreement | entropy & ensembles best; disagreement worst | dedup CI incl. 0 for H-D | cls-entropy/ensemble; disagreement rejected |
| RQ5 | Robustness to corruption? | 30-cell sweep ×9 groups | MRRS ConvNeXt .840 best, reliability .743 | exact recompute | Corruption hurts all; no arm robust |
| RQ6 | Calibration under corruption? | corruption_calibration.json | ECE .010→.632; temp →.587 | — | Calibration does NOT transfer |
| RQ7 | Missing-modality robustness (BraTS)? | subset24 MDP vs STD + ablation | zero-T2F Dice .680 vs .529 | n=4 test (pilot) | MDP helps missing-modality, small clean cost |
| RQ8 | Explainability faithfulness? | Grad-CAM random-120 + GC++ n=24 (new) | lift 3.56× (GC, n=119); GC 3.01× vs GC++ 2.05× (n=24) | mass-in-mask vs uniform | Partial localization; pituitary none |
| RQ9 | Leakage impact? | pHash overlap + dedup all arms | 402/1000 (40.2%); dedup acc −≤1.1pt | recomputed ×2 | Official absolutes optimistic |

New RQ justified by evidence? Only exploratory: "can a reliability estimator trained on corruption outcome beat IoU-gate?" — future work (P4), not claimed.
Further experiments required: full BraTS (RQ7 power), external validation (all RQs external validity) — blocked by approval/dataset (Section 13/23).
