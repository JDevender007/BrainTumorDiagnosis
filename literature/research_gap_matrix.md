# Research Gap Matrix

| Gap | Evidence in prior work / data | How this project addresses it | Experiment |
|---|---|---|---|
| Near-duplicate leakage in BRISC/Kaggle-style pools | BRISC train pools into 3,311 pHash clusters (largest 103) out of 5,000; image-level splits leak | Cluster-grouped train/val manifest; official test once; full+dedup external reporting | E01, E09 |
| Auxiliary seg heads that never influence classification | Historical failure mode documented in predecessor audit | Predicted soft mask pooled in forward (stop-grad configurable) | E02 vs E03 |
| Consistency losses in mismatched label spaces | Type-distribution vs region-probability KL is semantically invalid for BRISC (binary seg) and BraTS (WT/TC/ET) | Tumor-presence consistency (noisy-OR presence), empty-mask safe | E04 |
| Fusion evaluated only on clean data | Attention/concat comparisons typically clean-only | Primary endpoints under 30-cell corruption grid + MRRS | E08 |
| Uncertainty reported without abstention operating point | ECE alone doesn't tell deployer when to trust | Risk–coverage/AURC, selective risk, error-detection AUROC for MC-dropout, ensembles, temperature | E06, E10, E11 |
| BraTS modality dependence unmeasured for simple baselines | Multimodal models rarely ablated per-modality in small studies | Zeroed-modality inference per region (WT/TC/ET Dice+HD95) | E07 |
| Attention/saliency plausibility without faithfulness | Heatmaps shown, localization rarely quantified vs masks | Mass-in-mask vs uniform + cross-model comparison | E14 |
| Single-seed claims | Common in applied BRISC/Kaggle literature | ≥3 seeds primary arms, paired bootstrap + McNemar + Holm | E12 |

## Baselines compared (see baseline_comparison.md)

Classification: ResNet50, DenseNet121, EfficientNetV2-S, ConvNeXt-Tiny, Swin-T
(pretrained, same protocol). Segmentation: shared-encoder U-Net decoder
(proposed) vs lightweight no-skip decoder (historical-style) vs standalone
3D U-Net on BraTS. nnU-Net/UNETR/Swin-UNETR are documented comparators from
the literature but are not retrained within the 15-day/$100 budget; the
manuscript states this explicitly rather than implying equivalence.
