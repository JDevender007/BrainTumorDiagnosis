# TMI Results Audit (every number traced)

Sources: outputs/runs/*/eval_official_test/metrics.json (19, recompute exact), outputs/selective/*.json, outputs/research_selective/{selective_results,corruption_calibration}.json, outputs/statistics/statistics.json, outputs/runs/brats_subset_*/brats_eval_test.json, outputs/brats_local/ (masks+recompute), verification/master_completion/evidence/master_evidence.json + gradcampp_faithfulness.json, outputs/tables/*.md (5).

| Claim in TMI draft | Value | Traced evidence |
|---|---|---|
| Cluster split | 3,311 clusters; 3499/750/751; 0 spanning | data/splits/brisc_cluster_split.json; recomputed ×2 |
| Official-test overlap | 402/1000 (40.2%), 61 exact; dedup n=598 | leakage_recomputation; dedup_flags.npz |
| Main accs (3 seeds) | reliability .9857±.0035, concat .9873±.0032, cons .9863±.0038, attn .9800±.0035, DenseNet-cls .9770±.0035 | metrics.json ×15 primary runs |
| Single-seed baselines | ConvNeXt .9840, EffNet .9810, ResNet .9800, Swin .9650 | metrics.json s42 |
| Dice 2D | reliability .8577, concat .8600, cons .8516, attn .8508 | metrics.json per_sample_dice |
| Multitask>cls | p=0.0013 Holm-surviving | statistics.json (36 comparisons) |
| Dedup acc range / Dice Δ | .965–.985; Dice within .004 | table_dedup_all_arms.md |
| MRRS ranking | ConvNeXt .840>attn .793>Swin .776>concat .761>reliability .743>cons .713 | selective JSONs recomputed exact |
| Gate collapse | 0.53±0.007 clean | selective eval gate logs (manuscript §6.2) |
| Calibration clean/corrupt | ECE ~.010 clean; Gaussian-noise .632; temp .587 | corruption_calibration.json |
| Ensembles/temp | acc .987–.992; ECE .005–.014 | selective JSONs recomputed |
| Disagreement AURC | worse all arms (.130/.119 etc.); dedup +0.006 CI[-.001,.015] | selective_results.json |
| BraTS patch96 | STD WT/TC/ET .844/.724/.813 HD95 19.0/33.6/3.2; MDP .830/.705/.780 | brats_eval_test.json (both arms) |
| BraTS patch64 masks | Dice WT .743/TC .665/ET .728 mean .712; diff 0.0 vs aggregates | brats_mask_recompute.json |
| ASSD (new) | WT 6.99 / TC 11.08 / ET 4.20 mm | master_evidence.json (saved masks) |
| DeLong (new) | multitask tumor AUC 1.000 saturated → z non-estimable; vs DenseNet-cls p=0.41 ns | master_evidence.json |
| Grad-CAM | random-119 lift 3.56× (2.12/5.28/0.94); first-59 1.83× disclosed | gradcam_stats*.json |
| Grad-CAM++ (new) | n=24: GC 3.01× vs GC++ 2.05× | gradcampp_faithfulness.json |
| Efficiency | 18.43M params; 67.8 ms/batch1 RTX3050; 74.4MB ckpt | efficiency.json |

Unsupported-claim scan: no superiority from ns findings (abstract/results state ns explicitly); AUC saturation explained in §VIII of draft; BraTS always labelled subset/n=4; no external/clinical claims. Inconsistency fixed in TMI draft: original §5.1 "27/5/7 patients" corrected to verified 27/6/6 full / 16/4/4 subset.
