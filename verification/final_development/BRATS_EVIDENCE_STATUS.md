# BraTS Evidence Status (Phase 1A)

## What exists
- Training: subset24 (16 train/4 val/4 test cases, patient-disjoint) standard + modality-dropout arms completed on MI300X (outputs/runs/brats_subset_*/training_history.json). Full-modality test Dice (droplet, patch96): STD WT .844/TC .724/ET .813; MDP .830/.705/.780. Modality ablations stored in brats_eval_test.json (per-case Dice/HD95 + aggregates) — arithmetic verified.
- Prediction masks: **none were saved during droplet evaluation** (confirmed: 0 mask files in outputs/). 
- **This phase:** local re-evaluation (patch64, STD checkpoint, full-modality only) with `--save-masks-dir` (new flag in evaluation/brats_eval.py) saved 4 prediction masks → `outputs/brats_local/pred_masks_std/*.nii`. Independent recomputation from saved masks vs GT: WT .7434 / TC .6646 / ET .7277 mean Dice — **diff 0.0 vs same-run aggregates** (evidence: verification/submission_release/evidence/brats_mask_recompute.json). Patch64 local numbers are lower than droplet patch96 by context-size effect; both reported, neither hidden.

## Limitations (must stay visible)
- Test n=4 cases — pilot-scale; no generalization claim.
- Full 200-case training/evaluation NOT done (44.6 GB local dataset; compressed chunked upload feasible but not executed — requires owner spend approval).
- Droplet-evaluated (patch96) masks were not persisted; only aggregates/per-case JSONs exist for that run. Mask-level recomputation is available going forward via --save-masks-dir.

## Exact reproduction commands (local, subset)
```
python -m evaluation.brats_eval --checkpoint outputs/runs/brats_subset_unet3d_s42/best.pt \
  --manifest data/splits/brats_subset_manifest.json --split test --patch 64 --full-only \
  --save-masks-dir outputs/brats_local/pred_masks_std \
  --out outputs/brats_local/brats_eval_std_recompute.json
python -m experiments.run_brats --config configs/brats_subset.yaml --seed 42   # retrain (droplet or local GPU)
python -m experiments.run_brats --config configs/brats_subset.yaml --seed 42 --modality-dropout-p 0.3
```
