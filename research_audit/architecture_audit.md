# Architecture Audit (new implementation)

Proposed model: `models/multitask.py::ReliabilityGatedMultiTaskNet`
- Encoder (explicit feature map, no hooks): DenseNet121 default; ResNet50 /
  EfficientNetV2-S / ConvNeXt-Tiny / Swin-T supported (ViT excluded from the
  multitask zoo — no convolutional feature map; documented in baseline plan).
- Segmentation: U-Net-style decoder with encoder skips (DenseNet/ResNet) →
  1-channel binary logits; lightweight no-skip decoder retained only as comparator.
- Tumor branch: probability-weighted pooling with the *predicted* soft mask
  (configurable stop-grad). This fixes the predecessor's core flaw where the
  mask was never passed to the classifier.
- Fusion: concat / attention (comparators) / reliability gate (proposed).
  Gate inputs logged per evaluation: seg entropy, fg mass, disagreement
  (preliminary-classifier tumor-presence vs noisy-OR mask presence), quality
  contrast/sharpness. Gate is a scalar mix, zero-init → starts at 0.5.
- Heads: classification MLP + dropout "uncertainty head" (MC-dropout site).
- Consistency (training only): tumor-presence alignment (see losses.py) —
  NOT type-vs-region KL, which is semantically invalid for BRISC/BraTS.

Known limitations / deliberate choices:
- Reliability gate's preliminary classifier adds compute; disagreement uses
  no-grad preliminary probs (signals are inputs, not gradient paths).
- Seg decoder for EfficientNet/ConvNeXt/Swin falls back to lightweight
  (no taps) — multitask ablations use DenseNet121 to keep decoder fixed.
- BraTS uses a separate UNet3D (InstanceNorm). No 2D↔3D weight sharing.
- BatchNorm1d heads require batch >1 in train mode (standard); eval batch=1 OK.

Verified: 12 unit tests pass (shapes all fusions, presence function,
consistency synthetic agreement/disagreement, metrics vs known values,
tiny end-to-end training). Droplet smoke + 2-epoch probe on MI300X OK
(val macro-F1 0.95 @ epoch 2, ~34 s/epoch thereafter).
