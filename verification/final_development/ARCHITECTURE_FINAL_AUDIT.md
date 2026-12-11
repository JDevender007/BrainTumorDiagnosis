# Architecture Final Audit

Evidence: model probes (verification/evidence/env_models_checkpoints.json) + research tests (27 pass) + checkpoint load tests (22/22).

| Model | Location | Params (probe/trained) | Input→Output | Status |
|---|---|---|---|---|
| DenseNet121 cls | models/encoders.py + baselines.BackboneClassifier | ~8.0M backbone | 224²→[4] | PASS (probe fwd/bwd) |
| ResNet50 cls | same | — | 224²→[4] | PASS |
| EfficientNetV2-S cls | same | — | 224²→[4] | PASS |
| ConvNeXt-Tiny cls | same | 28,016,996 | 224²→[4] | PASS |
| Swin-T cls | same | 27,716,222 | 224²→[4] | PASS |
| ViT-B/16 | — | not implemented | — | PARTIAL (documented exclusion) |
| SimCLR/SSL | — | not implemented | — | PARTIAL (documented exclusion) |
| TumorAwareMultiTaskNet (predecessor) | archived/delivered separately | — | — | N/A (superseded; results archived, not reused) |
| ReliabilityGatedMultiTaskNet | models/multitask.py | 18,433,966 (reliability) | 224²→logits[4]+seg[1,224,224] | PASS all fusions |
| + concat fusion | models/fusion.py ConcatFusion | 18,236,105 | same | PASS |
| + attention fusion | models/fusion.py AttentionFusion | 18,236,619 | same | PASS |
| SelectiveMultitaskModel (research wrap) | models/research/proposed_model.py | (wraps above, 0 extra trainable) | + signals/abstention | PASS (tests) |
| UNet3D (BraTS) | models/unet3d.py | 1,401,221 @base16 | [4,96³]→[5,96³] | PASS (probe @base8 350,789) |

Checks: classifier heads replaced correctly (4 classes BRISC cls / 1ch binary seg / 5ch BraTS); feature dims verified by probes; pretrained ImageNet for encoders (probes used pretrained=False, no downloads); no label/metadata inputs (forward signature x only + optional seg_mask unused in research paths); loss assignment per config; checkpoint compatibility strict-load OK for all trained arms (evaluate runs executed on both local + droplet).
Documentation match: docs/ARCHITECTURE.md + manuscript §5 describe the implemented forward (predicted-mask pooling, gate signals incl. disagreement via preliminary head). One documented caveat: selective signals use peak presence while gate/consistency use noisy-OR presence — both defined in code docstrings; saturation limitation recorded (losses/research/proposed_losses.py).
