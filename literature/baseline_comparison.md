# Baseline Comparison Plan

All baselines share: BRISC cluster-grouped split (seed 42 manifest),
224px ImageNet-normalised inputs, AdamW + cosine LR, early stopping on
validation macro-F1, identical augmentation (train-only), ≥1 seed
(≥3 for DenseNet121-family primary comparisons). Official BRISC test is
evaluated once per final config.

## Classification baselines (2D, BRISC)

| Baseline | Implementation | Seeds | Notes |
|---|---|---|---|
| DenseNet121 | BackboneClassifier (pretrained) | 42,43,44 | Also the multitask encoder — isolates multitask/fusion effect |
| ResNet50 | BackboneClassifier | 42 | He et al. 2016 |
| EfficientNetV2-S | BackboneClassifier | 42 | Note: EfficientNet (Tan&Le 2019) vs V2 variant in torchvision |
| ConvNeXt-Tiny | BackboneClassifier | 42 | Liu et al. 2022 |
| Swin-T | BackboneClassifier | 42 | Liu et al. 2021 |
| ViT-B/16 | not in zoo | — | Excluded from multitask encoder (no conv feature map); documented, not silently dropped from discussion |

## Segmentation baselines

| Baseline | Task | Notes |
|---|---|---|
| Proposed U-Net-style decoder (skips) | BRISC binary | Part of proposed model |
| Lightweight no-skip decoder | BRISC binary | Historical-style comparator (ablation via seg_decoder config) |
| Shared-encoder U-Net (standalone) | BRISC binary | Same decoder family without tumor pooling/fusion |
| Standalone 3D U-Net (InstanceNorm) | BraTS WT/TC/ET | Separate pipeline; modality ablation E07 |
| nnU-Net / UNETR / Swin UNETR | literature only | Not retrained in budget; cited as reference points with their published protocols, never claimed as reproduced |

## Fusion comparators (E02/E03/E05)

concat (matched-parameter projection+MLP) · attention (free 2-way softmax) ·
reliability (proposed, signal-gated) · reliability without disagreement ·
reliability without quality signals · +consistency on/off (E04).

## Uncertainty comparators (E06/E10/E11)

single deterministic · MC-dropout T=20 (BN-eval) · deep ensemble (3 seeds,
mean probs) · temperature scaling (fit on val) · ensemble+temperature
(fit after averaging, per Rahaman & Thiery-style practice noted in lit DB).
