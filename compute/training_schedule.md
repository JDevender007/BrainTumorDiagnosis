# Training Schedule (AMD MI300X droplet, $1.99/hr)

Measured: BRISC epoch ≈ 34 s (110 batches, batch 32, MI300X, ROCm 10.2).
30-epoch run ≈ 15–18 min + eval minutes. Queue (`queue.sh` on droplet):

Phase A (primary, seeds 42/43/44 each): reliability · concat · attention ·
reliability+consistency(0.5) · DenseNet121 classification-only.
Phase B (seed 42): ResNet50 / EfficientNetV2-S / ConvNeXt-Tiny / Swin-T
classification-only.

Each run: train (val-selected best checkpoint) → evaluate val → evaluate
official BRISC test (once per config). Estimated total ≈ 19 runs ≈ 5–7 droplet-hours ≈ $10–14.

BraTS 3D arm: code-complete; full-volume training requires uploading the
44.6 GB local BraTS subset (chunked tar). Decision gate after Phase A
results + remaining credit check. Local BraTS smoke on RTX 3050 verifies code paths meanwhile.
