# Section 10 — Classification & Segmentation Baselines

Status: PARTIAL (ViT-B/16 now implemented but UNTRAINED; several 3D baselines absent).

## Classification (BRISC, cluster split, official test) — all pairs protocol-identical
| Baseline | Impl | Trained evidence | Params | Official acc |
|---|---|---|---|---|
| CNN2D (scratch) | encoders.py custom | NOT trained (no checkpoint) | — | — |
| DenseNet121 cls-only | BackboneClassifier | ×3 seeds, best.pt | ~8M | .9770±.0035 |
| ResNet50 cls | BackboneClassifier | s42 | — | .9800 |
| EfficientNetV2-S cls | BackboneClassifier | s42 | — | .9810 |
| ConvNeXt-Tiny cls | BackboneClassifier | s42 | 28,016,996 | .9840 |
| Swin-T cls | BackboneClassifier | s42 | 27,716,222 | .9650 |
| **ViT-B/16** | **ViTClassifier ADDED this phase** (torchvision vit_b_16, head replace, dict contract) | **forward-contract test ONLY (CPU, pretrained=False); NO checkpoint, NO metrics — must not be cited as evaluated** | ~86M (standard) | — |
Multitask arms (reliability/concat/attention/consistency ×3) in Section 13.

## Segmentation
| Baseline | Impl | Evidence |
|---|---|---|
| 2D UNet decoder (in multitask) | models/multitask.py | Dice .851–.860 all arms ✓ |
| 3D U-Net (BraTS) | models/unet3d.py 1,401,221 @base16 | subset24 trained ×2 arms ✓ |
| nnU-Net | NOT implemented (referenced as literature only) | — |
| Attention U-Net | NOT implemented | — |
| UNETR / Swin-UNETR | NOT implemented | — |

Pretrained weights: ImageNet torchvision weights used for trained encoders (provenance documented); ViT test used pretrained=False (no download). Inference time: reliability 67.8 ms/batch1 RTX3050 (efficiency.json). Memory: local runs fit 4GB at batch config in configs.
Files changed: models/baselines.py (+ViTClassifier), tests/test_master_completion_gaps.py (forward contract).
