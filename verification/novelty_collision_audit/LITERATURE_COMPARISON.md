# Literature Comparison — side-by-side (definitions/denominators checked)

| Dimension | This project | Vajjhala et al., Information 17(11):1175 (2026-11-19) | Huang et al., Front Med 13:1955863 (2026-10-08) |
|---|---|---|---|
| Dataset | BRISC 2025, 6000 (5000/1000) verified on disk; seg 3933+860 pairs | BRISC 2025, 6000, official 5000/1000; sizes vary 174–1365px | BRISC2025 6000; after byte-SHA dedup 4955/995; seg subset 856 masked test |
| Exact method | pHash τ≤6 (ours) + SHA sampled audit | SHA-256 of decoded pixels (exact) + pHash | SHA-256 of stored bytes (exact, collapses 45 train/5 test) then pHash screen |
| pHash impl | PIL greyscale→32×32 BILINEAR, DCT ortho 8×8 incl DC, >median | Greyscale→32×32, DCT, 8×8 block, >median (ImageHash 4.3.2 in re-implementation); distances even | ImageHash 4.3.1 phash: L-mode, Lanczos 32×32, DCT, 8×8 incl DC vs median, hash_size=8 |
| Threshold | τ=6 clusters (train pool only) | τ=4 fixed BEFORE training; sensitivity {0,2,4,6,8}; visual+ECC precision review | τ=6 AND same label+same plane; components over train+test |
| Headline overlap | 402 unique test ≤6 vs 3,499 cluster-train; 61 unique test d=0 vs same | 439 cross-split PAIRS ≤4 (128 d0); 104 train pixel-identical →101 test | Screened pool 3,781 from 4,950 post-SHA; 1,135–1,151 replacements/fold (constructed condition, not original pool) |
| Grouping | Union-find clusters over official train; whole clusters→3499/750/751 | Connected components over all 6000 (4881 groups, max16); remove test-connected train →5477 retained | Pseudo-patient components (train+test graph); grouped 5 folds of screened pool |
| Models | Fine-tuned DenseNet multitask fusions + 5 cls baselines | Frozen ResNet18/50 + DINOv2 ViT-S/14 linear probes | Unified MedNeXt-B seg+cls (shared encoder), 5-fold ensembles |
| Seeds/stats | 3 seeds primary; paired bootstrap+McNemar+Holm (36); DeLong added | 3 seeds (42/52/62); GROUP bootstrap (954 test groups), McNemar+Holm, Kendall τ | 5 seeds; hierarchical seed+pseudo-cluster bootstrap 10k; McNemar/Wilcoxon/DeLong post hoc |
| Calibration | ECE/Brier/temp; corruption collapse .010→.632 | ECE/logloss/Brier; oracle temp diagnostic; heads under-confident | ECE15 .0324 screened; Brier .0540; paired calibration diffs |
| Selective | Risk-coverage/AURC; disagreement falsified under corruption | Confidence AURC (clean) | No selective-prediction endpoint (calibration descriptive) |
| Robustness | 30-cell corruption grid, MRRS | None (distribution-shift controls instead) | None (augmentation robustness perturbations in training) |
| Key results | Dedup acc .965–.985; multitask>cls p=.0013 | Filtered macro-F1 DINOv2 77.3±0.1% (vs ~99% unfiltered literature); meningioma recall 50–53%; in-pool val overstates by 9.7–13.5pts | Screened acc .9652±.0023 Dice .7894±.0031; contaminated−screened acc +.0261 [.0207,.0318], Dice +.0315, meningioma recall +.0746 |
| Novelty stance | Evaluation paper (post-audit repositioning) | "We make no claim of novelty from model comparison" — audit protocol is contribution | 4 methodological contributions (matched design, screen calibration, hierarchical bootstrap, endpoint separation); interventions explicitly post hoc (no preregistration available) |

Dates matter: both collision papers precede this project's Dec 2026 experiment commits. Any revised manuscript must cite both in Introduction/Related Work and position overlap honestly.
