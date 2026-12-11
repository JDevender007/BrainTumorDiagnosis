# Methodology Validation

Evidence: code inspection (datasets/, training/, losses/, evaluation/research/) + second-audit recomputations + 27 passing tests.

- **Preprocessing (2D):** PIL RGB convert → resize 224 (bilinear image / NEAREST mask) → ToTensor → fixed ImageNet normalize (not fitted on any split) ✓. Mask threshold ≥128 (anti-aliased PNGs) ✓.
- **Alignment:** single shared flip decision for image+mask in BriscPairedDataset.__getitem__ (seeded per index; verified by QC overlays evidence/qc/brisc_overlays.png) ✓. BraTS patch sampling crops volume+seg identically ✓ (brats_overlays.png).
- **Augmentation:** train-only (flip + ColorJitter in training dataset; eval datasets augment=False) ✓. Corruptions eval-only except BraTS modality-dropout *training* arm (labelled ablation) ✓.
- **Normalization (BraTS):** per-case, per-modality z-score within >0 brain mask; all-zero (dropped) modality → zeros ✓ no cross-case fitting.
- **Seeds:** set_seed (random/np/torch/cuda-all, cudnn deterministic default) in trainer; per-run seeds in run_info.json; DataLoader generator seeded; worker_init_fn reseeds workers. Nondeterminism: GPU atomics cross-device (documented), shot-noise generator bug found+fixed+test-locked during development.
- **Optimization:** AdamW + cosine, AMP (device-type aware), grad-clip 1.0, correct grad-accumulation (zero-grad at window start, remainder stepped — fixes predecessor bug), early stopping patience 7 on **validation** macro-F1 ✓.
- **Checkpoint selection:** best.pt by validation metric only; test via separate CLI after training ✓. Resume restores model/optimizer/scheduler/scaler/RNG (exercised across 2 power-offs) ✓.
- **Losses:** CE (no label smoothing in headline protocol), Dice+BCE binary seg (empty-GT handled by smoothing + explicit empty metrics), presence consistency (stop-grad targets; noisy-OR saturation caveat documented), Dice+CE multiclass BraTS. All finite in tests ✓.
- **Calibration/selective fitting:** temperature + abstention thresholds fitted on validation only (evaluation/research + selective_study) ✓ test untouched for fitting.
- **No GT leakage at inference:** classifier consumes predicted fg_prob (stop-grad configurable), never GT mask; reliability signals computed from model outputs only ✓ code-verified.
- **Class weighting:** none in headline multitask (CE unweighted); weighted-CE implemented as config option only.

Verdict: methodology PASS with documented caveats (presence saturation, GPU atomics nondeterminism across devices).
