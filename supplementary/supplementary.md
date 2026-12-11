# Supplementary Material (draft)

- S1. BRISC cluster-split statistics (3,311 clusters; largest 103) and
  per-split class counts — from data/splits/brisc_cluster_split.json.
- S2. Full per-corruption accuracy tables (10 corruptions × 3 severities × arms).
- S3. Per-sample predictions (probs/labels/fg) for official-test evaluations.
- S4. Gate-signal distributions (entropy, fg-mass, disagreement, quality)
  and gate values by correctness: correct vs incorrect, clean vs corrupted.
- S5. BraTS per-case WT/TC/ET Dice + HD95 tables (full + modality-ablated).
- S6. Efficiency measurements (params, latency batch-1 warmed, peak GPU memory, checkpoint size).
- S7. Training histories for all runs (epoch-level losses/val-F1).
- S8. Grad-CAM faithfulness details (mass-in-mask per class, uniform baseline).
- S9. Statistical test details (bootstrap settings, McNemar discordant counts, Holm-adjusted p).
- S10. Environment: AMD MI300X droplet spec + local CUDA env, package versions.

All items generated from measured outputs; none are illustrative-only.


---

## Appendix A. Main results (official BRISC test)
| Model (group) | Accuracy | Macro-F1 | ECE15 | Brier | Seg Dice (tumor) | Seeds |
|---|---|---|---|---|---|---|
| brisc_baseline_cls-convnext_tiny | 0.9840 ± 0.0000 (n=1) | 0.9851 ± 0.0000 (n=1) | 0.0141 ± 0.0000 (n=1) | 0.0285 ± 0.0000 (n=1) | - | 1 |
| brisc_baseline_cls-densenet121 | 0.9770 ± 0.0035 (n=3) | 0.9785 ± 0.0029 (n=3) | 0.0167 ± 0.0011 (n=3) | 0.0386 ± 0.0025 (n=3) | - | 3 |
| brisc_baseline_cls-efficientnet_v2_s | 0.9810 ± 0.0000 (n=1) | 0.9824 ± 0.0000 (n=1) | 0.0163 ± 0.0000 (n=1) | 0.0313 ± 0.0000 (n=1) | - | 1 |
| brisc_baseline_cls-resnet50 | 0.9800 ± 0.0000 (n=1) | 0.9794 ± 0.0000 (n=1) | 0.0160 ± 0.0000 (n=1) | 0.0311 ± 0.0000 (n=1) | - | 1 |
| brisc_baseline_cls-swin_t | 0.9650 ± 0.0000 (n=1) | 0.9669 ± 0.0000 (n=1) | 0.0229 ± 0.0000 (n=1) | 0.0582 ± 0.0000 (n=1) | - | 1 |
| brisc_reliability_densenet121-attention | 0.9800 ± 0.0035 (n=3) | 0.9797 ± 0.0034 (n=3) | 0.0177 ± 0.0059 (n=3) | 0.0352 ± 0.0103 (n=3) | 0.8508 ± 0.0088 (n=3) | 3 |
| brisc_reliability_densenet121-concat | 0.9873 ± 0.0032 (n=3) | 0.9871 ± 0.0032 (n=3) | 0.0116 ± 0.0026 (n=3) | 0.0235 ± 0.0055 (n=3) | 0.8600 ± 0.0024 (n=3) | 3 |
| brisc_reliability_densenet121-reliability | 0.9857 ± 0.0035 (n=3) | 0.9863 ± 0.0031 (n=3) | 0.0131 ± 0.0033 (n=3) | 0.0262 ± 0.0048 (n=3) | 0.8577 ± 0.0055 (n=3) | 3 |
| brisc_reliability_densenet121-reliability_cons0.5 | 0.9863 ± 0.0038 (n=3) | 0.9862 ± 0.0040 (n=3) | 0.0112 ± 0.0032 (n=3) | 0.0237 ± 0.0063 (n=3) | 0.8516 ± 0.0062 (n=3) | 3 |

## Appendix B. Selective / robustness (seed42 checkpoints, validation robustness)
| Group | MRRS (val, seed42) | MC entropy AUROC | MC MI AUROC | Ensemble test acc | Ensemble ECE | +Temperature ECE | T |
|---|---|---|---|---|---|---|---|
| convnext_tiny | 0.8395 | 0.9368 | 0.9216 | 0.9840 | 0.0141 | 0.0063 | 2.0187 |
| densenet121 | 0.6950 | 0.9536 | 0.9547 | 0.9830 | 0.0119 | 0.0073 | 1.1566 |
| efficientnet_v2_s | 0.6518 | 0.9471 | 0.9355 | 0.9810 | 0.0163 | 0.0080 | 1.6042 |
| resnet50 | 0.7322 | 0.9493 | 0.9495 | 0.9800 | 0.0160 | 0.0071 | 1.7929 |
| swin_t | 0.7762 | 0.9208 | 0.8791 | 0.9650 | 0.0229 | 0.0138 | 1.4373 |
| attention | 0.7934 | 0.7823 | 0.7992 | 0.9850 | 0.0090 | 0.0085 | 1.3881 |
| concat | 0.7611 | 0.9711 | 0.9779 | 0.9880 | 0.0065 | 0.0054 | 1.5176 |
| reliability | 0.7427 | 0.9146 | 0.9201 | 0.9870 | 0.0062 | 0.0075 | 1.1065 |
| reliability_cons0.5 | 0.7134 | 0.9387 | 0.9393 | 0.9920 | 0.0079 | 0.0079 | 1.2302 |

## Appendix C. BraTS subset modality ablation (test n=4 cases)
| Model (subset24 test, n=4 cases) | WT Dice | TC Dice | ET Dice | Mean |
|---|---|---|---|---|
| UNet3D standard full | 0.844 | 0.724 | 0.813 | 0.793 |
| UNet3D standard zero:t1n | 0.701 | 0.485 | 0.482 | 0.556 |
| UNet3D standard zero:t1c | 0.807 | 0.482 | 0.509 | 0.599 |
| UNet3D standard zero:t2w | 0.769 | 0.749 | 0.774 | 0.764 |
| UNet3D standard zero:t2f | 0.449 | 0.548 | 0.590 | 0.529 |
| UNet3D standard zero:only_t1c | 0.144 | 0.113 | 0.135 | 0.131 |
| UNet3D standard zero:only_t2f | 0.684 | 0.168 | 0.102 | 0.318 |
| UNet3D modality-dropout(p=0.3) full | 0.830 | 0.705 | 0.780 | 0.772 |
| UNet3D modality-dropout(p=0.3) zero:t1n | 0.802 | 0.658 | 0.717 | 0.726 |
| UNet3D modality-dropout(p=0.3) zero:t1c | 0.826 | 0.465 | 0.449 | 0.580 |
| UNet3D modality-dropout(p=0.3) zero:t2w | 0.819 | 0.661 | 0.773 | 0.751 |
| UNet3D modality-dropout(p=0.3) zero:t2f | 0.721 | 0.617 | 0.702 | 0.680 |
| UNet3D modality-dropout(p=0.3) zero:only_t1c | 0.155 | 0.101 | 0.122 | 0.126 |
| UNet3D modality-dropout(p=0.3) zero:only_t2f | 0.653 | 0.178 | 0.163 | 0.331 |

## Appendix D. Efficiency (reliability seed42, local RTX 3050 batch1)
```json
{
  "model": "reliability_s42",
  "parameters": 18433966,
  "latency_ms_batch1": 67.81931400299072,
  "peak_gpu_mem_mb": 201.591808,
  "device": "cuda",
  "checkpoint_mb": 74.390083
}
```
## Appendix E. Grad-CAM faithfulness (reliability seed42, 59 tumor slices)
```json
{
  "n": 59,
  "mass_in_mask_mean": 0.03424216665399669,
  "uniform_mean": 0.018725611272051194,
  "lift_vs_uniform": 1.8286274427315834
}
```
## Appendix F. Notes
- MRRS computed on validation split; corruption grid in datasets/corruptions.py (30 cells).
- Temperature fitted on validation only; ensembles are 3-seed means.
- BraTS subset: 24 cases (16/4/4 patient-level) from the 200-case local pool; full run documented in reproducibility/.
- All checkpoints: outputs/pullback/ (assembled from droplet tar) + per-run best.pt copies.
