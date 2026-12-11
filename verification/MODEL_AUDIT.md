# Model Audit

Evidence: `evidence/env_models_checkpoints.json` (probes with pretrained=False, no downloads; checkpoint loads).

| Claimed model | File/class | Probe result | Params | Verdict |
|---|---|---|---|---|
| DenseNet121 | models/encoders.py BackboneEncoder + baselines.BackboneClassifier | fwd/bwd OK [2,4] | ~8.0M backbone (cls total in registry) | PASS |
| ResNet50 | same | OK | — | PASS |
| EfficientNetV2-S | same | OK | — | PASS |
| ConvNeXt-Tiny | same | OK (28.0M cls total) | 28,016,996 | PASS |
| Swin-T | same | OK (27.7M total) | 27,716,222 | PASS |
| ViT-B/16 | — | **Not implemented** (grep: 0 hits in code) | — | PARTIAL (documented exclusion) |
| SimCLR / SSL | — | **Not implemented** (grep: 0 hits) | — | PARTIAL (documented exclusion) |
| TumorAwareMultiTaskNet (predecessor) | — (deleted with old project; archived results only) | N/A in this repo | — | N/A (superseded by ReliabilityGatedMultiTaskNet) |
| ReliabilityGatedMultiTaskNet (proposed) | models/multitask.py | All 3 fusions fwd/bwd OK; seg [2,1,224,224]; gate [2,1] in (0,1) | reliability 18,433,966; concat 18,236,105; attention 18,236,619 | PASS |
| UNet3D (BraTS) | models/unet3d.py | [1,5,32,32,32] OK | 350,789 @base8 probe; 1,401,221 @base16 trained | PASS |
| CNN2D (predecessor custom) | — | Not in new repo | — | N/A |

## Architecture-vs-documentation checks
- Multitask forward: encoder→seg decoder (UNet skips for DenseNet/ResNet; lightweight fallback others)→fg_prob→TumorPool (predicted mask, stop-grad configurable)→fusion→cls head. Matches manuscript/docs/ARCHITECTURE.md. **Predicted mask is consumed in forward** (verified in code + ablation differences in results).
- Reliability gate: scalar sigmoid gate from 5 signals (seg entropy, fg mass, disagreement via preliminary head, quality contrast/sharpness), zero-init last layer. Implemented as documented; empirically near-constant (SD 0.007) — documented negative finding, not a code/doc mismatch.
- Consistency loss: tumor-presence alignment in losses/losses.py `tumor_presence_consistency`; unit tests verify low loss at agreement, high at disagreement. Matches manuscript §5.4. NOT type-vs-region KL.
- Loss weighting: fixed weights default; uncertainty weighting implemented (log-var) but not used in headline runs (config `weighting: fixed` in all run configs — verified in run_info/config_used).
- Pretrained weights: torchvision ImageNet defaults for encoders (except probes/audit models with pretrained=False); fine-tuning = full network (no frozen layers in configs).
- Checkpoint compatibility: all 22 local best.pt load_ok=True; multitask state keys match fresh builds (load test in evidence; strict load exercised by evaluate runs on droplet + local Grad-CAM load).

## Issues
- MEDIUM: ViT/SimCLR absent vs Phase-5 checklist of predecessor prompt — exclusions are documented in literature/baseline_comparison.md and manuscript limitations; not hidden defects.
- LOW: SegDecoderUNet channel halving heuristic (`max(base, cin//2)`) is backbone-specific in effect; verified shapes for DenseNet (default) — other encoders fall back to lightweight decoder by design.

## Update 2026-12-11 (second audit)
Research modules added and tested: models/research/{proposed_model,reliability_estimator,selective_prediction,uncertainty_module,feature_fusion}.py. Selective signals use **peak presence** (max fg) — noisy-OR saturation flaw found by tests and documented (losses/research/proposed_losses.py). All prior encoder/multitask probes stand (unchanged code); checkpoint spot-hash identical to first-audit registry. ViT/SimCLR still absent (documented).
