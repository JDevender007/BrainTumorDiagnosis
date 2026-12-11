# Section 12 — AMD MI300X & Compute Optimization (historical audit)

Status: PARTIAL (historical values verified from records; NO new AMD benchmarks — droplet destroyed per owner instruction, not recreated).

## Verified historical environment (from amd_environment.md + run logs)
- Droplet: brain-tumor-research ID 628527192, ATL1, MI300X ×1 192 GB, $1.99/GPU/hr (console-verified during build phase).
- Software: ROCm 10.2, torch 2.15.0+rocm10.2.0, Ubuntu 24.04, Python 3.13 — verified live on droplet during build (pip list + tensor alloc test).
- MONAI: NOT installed/used (requirements mark optional; codebase uses torch/nibabel directly) — compatibility question moot, documented.
- Mixed precision: AMP bf16-capable path device-aware (autocast dtype by device type); training configs identical local/droplet.
- Performance: 19 BRISC runs + selective evals + BraTS subset training completed on MI300X (logs/histories preserved); local RTX 3050 batch-1 inference 67.8 ms (reliability).

## Cost records (verified vs estimates separated)
- Credit $100 (AMD program), expiry 2026-12-28. Last LIVE-verified balance $85.41 (Dec 11, second audit + re-verified by assistant at destruction). Total droplet usage shown $14.59 at destruction check.
- Reservation-while-off ~$0.9/hr: INFERRED from billing snapshots — estimate, labelled as such, never presented as tariff fact.
- Droplet DESTROYED 2026-12-11 per owner instruction (console Destroy confirmed; /gpus/628527192 redirects to landing). Billing stopped; remaining credit unusable after expiry but cannot burn. $0 new spend in Master Completion phase.

## Local compatibility (this phase)
Clean venv CPU torch 2.15.0+cpu: 32 tests pass (Section 17). No ROCm available locally — ROCm-specific paths untested this phase (historical evidence stands).
Files: compute/gpu_usage.csv (destroy entry committed 8bf1061).
