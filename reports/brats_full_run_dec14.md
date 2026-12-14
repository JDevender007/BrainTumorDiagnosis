# Full BraTS Run — 2026-12-14 (droplet brain-tumor-brats2)

## Environment
- Droplet: `brain-tumor-brats2`, ID 629633748, ATL1, 1× MI300X (205.8 GB VRAM), 20 vCPU, 235 GB RAM
- IP 165.245.140.148; PyTorch 2.10.0+rocm7.0 (image PyTorch 2.15.0 ROCm 10.2); venv `/opt/venv`
- Code: `D:\brats_code_bundle.zip` (284 files) + `configs/brats_seg_parallel.yaml` + split manifests

## Data
- Upload: `reproducibility/upload_parallel.py`, 67 × 100 MB parts, peak 3 streams (2.96 MB/s); ~2.5 h wall including two stalls (0.02–0.43 MB/s) recovered by kill + resume
- Verified remote: 201 case dirs under `data/raw/BraTS2024`, 5 files each (t1c/t1n/t2f/t2w/seg), **1,000 files, 44.59 GB uncompressed**

## Training launch
- Config: `configs/brats_seg_parallel.yaml` — UNet3D 1.40 M params, patch 96³, batch 4, accum 1 (effective 4 = identical protocol to `brats_seg.yaml` batch2×accum2), 60 epochs, lr 3e-4, AMP, patience 12
- Split: `data/splits/brats_split.json` (136 train / 32 val / 32 test, patient-grouped)
- 8 concurrent runs, seeds 42–45 × {STD, MDP p=0.3}:
  - `logs/std_s{42..45}.log`, `logs/mdp_s{42..45}.log`, launched via nohup
- Page cache warmed before launch (44.6 GB dataset resident in 235 GB RAM)

## Measured behaviour (epoch 2, all 8 running)
- VRAM: **50.5 GB / 205.8 GB** (≈6.3 GB per process)
- GPU use: 100 %
- Per-run rate: **~1.07 it/s** (204 steps/epoch) → **~3.2 min/epoch** → **~3.2 h for 60 epochs**
- Notes: first smoke step took 88 s (cold NIfTI read); warm-cache steps are ~0.9 s. Effective batch size held at 4 per protocol; VRAM headroom exists but the limiter is the per-sample NIfTI reload in `datasets/brats.py` (no in-process cache), not GPU memory — adding runs would slow all arms rather than increase total throughput.

## Pending after training
1. Eval each checkpoint: `python -m evaluation.brats_eval --checkpoint outputs/runs/<run>/best.pt --manifest data/splits/brats_split.json --split test --patch 96 --save-masks-dir outputs/runs/<run>/pred_masks_test --out outputs/runs/<run>/brats_eval_fulltest.json`
2. Pull back checkpoints + JSONs + masks (scp)
3. Local recomputation of Dice/HD95/ASSD from saved masks vs GT
4. Update manuscript BraTS section (currently n=4 pilot: WT .844 / TC .724 / ET .813) with full n=32 test results
5. Destroy droplet on owner confirmation

## Run names (outputs/runs/)
`brats_unet3d_s42`, `brats_unet3d_mdp0.3_s42`, `brats_unet3d_s43`, `brats_unet3d_mdp0.3_s43`, `brats_unet3d_s44`, `brats_unet3d_mdp0.3_s44`, `brats_unet3d_s45`, `brats_unet3d_mdp0.3_s45`
