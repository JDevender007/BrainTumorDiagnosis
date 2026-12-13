# Cloud Handoff — Resume Tomorrow (written 2026-12-11 evening)

## State at stop
- Droplet `brain-tumor-brats` (ID 628909205, MI300X ATL1) **DESTROYED** per owner instruction (graceful SSH poweroff first, console Destroy confirmed by redirect to /gpus landing). Billing stopped.
- Credit at creation: $67.64 (expiry ~2026-12-28, 17 days). Droplet lifetime ~1.8h ≈ $3.6 GPU cost (estimate). Exact remaining balance: verify on AMD Billing page tomorrow.
- Upload progress lost with droplet: ~28% of dataset parts had landed remotely. **No local loss** — everything needed is on this PC.

## Local assets ready for tomorrow (no recompression needed)
- `D:\brats_full.tar.gz` — 6,972,819,661 bytes, verified 1,201 entries (200 cases × 5 files)
- `D:\upload_parts100\` — 67 × 100 MB parts (pre-split)
- `D:\brats_code_bundle.zip` — code (284 files, 0.9 MB; NOTE: created before configs/brats_seg_parallel.yaml — upload that file separately)
- SSH key: `C:\Users\ROG STRIX\.ssh\id_ed25519_amd_braintumor` (saved in AMD account as `braintumor-devcloud-2026`)
- Project: `D:\Projects\BrainTumorDiagnosis`, branch research/novelty-development tracking origin/main; GitHub repo now contains only this project on main.

## Tomorrow's exact steps
1. Login AMD console → create MI300X ×1, ATL1, PyTorch 2.15.0 (ROCm 10.2) image, SSH key braintumor-devcloud-2026, name e.g. `brain-tumor-brats2`. Get new IP from Networking tab.
2. SSH: `apt-get update && apt-get install -y python3-pip python3-venv` (ignore ROCm repo GPG warning), `python3 -m venv /opt/venv`, pip install torch torchvision from `https://download.pytorch.org/whl/rocm7.0` (verified working: torch 2.10.0+rocm7.0, MI300X visible), then numpy/scipy/scikit-learn/pandas/nibabel/pillow/tqdm/pyyaml/pytest.
3. Upload code.zip + `configs/brats_seg_parallel.yaml` + `data/splits/brats_split.json` + `brats_subset_manifest.json`; extract; import-check.
4. Upload dataset with `python reproducibility/upload_sequential.py D:\brats_full.tar.gz /shared-docker/brain-tumor/data/raw <NEW_IP>` (edit script default? IP is argv — pass new IP). It reuses D:\upload_parts100, skips nothing remotely (fresh droplet) — expect ~70 parts ≈ 70–110 min. LESSONS: do NOT use >3 parallel scp (SSHD throttles/bans: 8 workers collapsed, 6 throttled; sequential stable; one hung part recovered by kill+resume).
5. Verify remote: `find /shared-docker/brain-tumor/data/raw -type f | wc -l` == 1000.
6. Train 4 concurrent (from /shared-docker/brain-tumor, /opt/venv/bin/python):
   - `-m experiments.run_brats --config configs/brats_seg_parallel.yaml --seed 42`
   - same + `--modality-dropout-p 0.3 --seed 42`
   - same STD `--seed 43`; same MDP `--seed 43`
   Launch via nohup background + logs; monitor rocm-smi (expect ~25–50GB total, model is small).
7. Eval each: `python -m evaluation.brats_eval --checkpoint outputs/runs/<run>/best.pt --manifest data/splits/brats_split.json --split test --patch 96 --save-masks-dir outputs/runs/<run>/pred_masks_test --out outputs/runs/<run>/brats_eval_fulltest.json` (check CLI arg names in evaluation/brats_eval.py; modality ablation included by default unless --full-only).
8. Pull back: scp checkpoints + brats_eval_fulltest.json + training_history.json per run to local outputs/runs/<run>/.
9. Local verification: strict-load checkpoints, recompute Dice/HD95/ASSD from saved masks vs GT (script pattern: verification/submission_release evidence + master_evidence ASSD code).
10. Update reports (novel_architecture_report addendum not needed; BraTS section of manuscript drafts), commit, then power off droplet and confirm destroy instruction with owner.

## Local fallback if cloud not approved tomorrow
30-epoch reduced protocol on RTX 3050: ~0.68 s/step × 16,320 steps ≈ 3.1h compute + overhead per arm (patch96 batch2 accum2 config brats_seg.yaml with --epochs 30).

## User instruction 2026-12-13: maximize parallel VRAM use (~100 GB target)
- When droplet capacity returns: run MULTIPLE trainings in parallel targeting ~100 GB VRAM utilization on the MI300X (192 GB card).
- Registered plan: launch 8 concurrent runs (STD + MDP × seeds 42/43/44/45), configs/brats_seg_parallel.yaml (batch4 × accum1, effective batch 4 = original protocol), then check `rocm-smi` VRAM; add processes / raise per-process batch (keeping effective batch via accumulation) until ~100 GB is reached, while monitoring that total throughput actually improves (GPU compute is likely the real bottleneck — report actual VRAM + throughput honestly, do not fake utilization by wasteful allocations).
- Per-process VRAM estimate (batch4 patch96 AMP): ~6–12 GB → 8 processes ≈ 50–96 GB. Adjust count to land near 100 GB.
- Upload remains sequential (SSHD throttling lesson); parallelism applies to TRAINING runs only.

## Update 2026-12-12 (today)
- Overnight billing settlement: Available Credits $64.59 → **$63.89** (−$0.70 final true-up; total usage $36.11). Frozen thereafter (verified live ×3).
- Droplet recreation attempted: ATL1 + RIC1 both "GPUs currently unavailable" (on-demand and spot). Owner chose WAIT FOR CLOUD CAPACITY.
- Resume trigger: user pings "check" → re-open https://devcloud.amd.com/gpus/new (MI300X x1, PyTorch 2.15.0 ROCm 10.2 image id 255564206, SSH key braintumor-devcloud-2026, name brain-tumor-brats2) → if capacity available create → pip/venv/torch steps above → upload via reproducibility/upload_sequential.py (D:\upload_parts100, 67×100MB, sequential ONLY — parallel scp triggers SSHD throttling) → train 4 concurrent (configs/brats_seg_parallel.yaml) → eval with --save-masks-dir → pullback → local verify → poweroff + destroy on confirmation.
- Local assets unchanged: D:\brats_full.tar.gz (6.97GB), D:\upload_parts100 (67 parts), D:\brats_code_bundle.zip.
