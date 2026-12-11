# AMD Cloud Cost and Compatibility

## Verified facts (2026-12-10/11, with evidence)
- Account: AMD AI Developer Program member (Devender J, Builder 500 pts) — seen logged-in in console during build.
- Credit: **$100.00 available, expiry 2026-12-28** (billing page 2026-12-11 morning: Credits applied $13.25, Available $86.75). **Current balance NOT re-verified in this audit** (browser logged out; droplet OFF).
- Droplet: `brain-tumor-research` (628527192), ATL1, plan gpu-mi300x1-192gb-devcloud: 1× MI300X 192 GB (gfx942, 191 GB usable reported), 20 vCPU, 240 GB RAM, 720 GB boot NVMe.
- Price: **$1.99/GPU/hr** (console total-cost + billing). Storage/network pricing: **not separately verified** (boot disk included in droplet; no volumes purchased).
- Image: PyTorch 2.15.0 (ROCm 10.2) Ubuntu 24.04 marketplace container `rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0`; torch 2.15.0+rocm10.2.0, Python 3.14.4 in container. Verified smoke: cuda(HIP) available, fwd/bwd, AMP, checkpoint save/restore — full training executed (19 runs).
- Billing while off: inferred ~$0.9/hr reservation (billing total $13.25 vs ~$4.9 on-time Dec 10) — provider dialog confirms billing continues while off; destroy stops billing. **Exact off-rate NOT VERIFIED** (no tariff page fetched).
- Spend estimate to date: $13.25 verified (Dec 11 AM) + Dec 11 session ~1.8 h on (~$3.6) + off-reservation since. Remaining ≈ $80±3 (estimate only; verify in console).

## Current state
Droplet **powered off gracefully via SSH `poweroff`** at end of final session (verified: SSH timeout + console Offline at that time). SSH key `braintumor-devcloud-2026` (local private key path recorded in reproducibility/amd_environment.md; never commit private key).

## Manual checks for the owner (exact next actions)
1. Log in at devcloud.amd.com → Billing: confirm Available Credits + expiry date.
2. Droplet page: confirm status Offline; note any "destroyed after credit used" warnings.
3. Decide: **destroy** (stops reservation billing; all artifacts already pulled+verified locally) vs keep off (burns ~$0.9/hr until Dec 28 expiry/credit exhaustion, then auto-destroy risk).
4. If powering on again: estimate hours × $1.99 first; keep ≥$10 reserve; shut down via SSH `poweroff` when SSH responsive.

## Compatibility risks
ROCm-specific: MIOpen kernel warnings harmless; no CUDA-only ops in code (HIP abstraction verified). Container pip installs (sklearn/scipy/nibabel) not persisted across droplet destruction — reinstall script in reproducibility/installation_commands.sh.
