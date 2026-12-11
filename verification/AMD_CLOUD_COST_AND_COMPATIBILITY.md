# AMD Cloud Cost and Compatibility (second audit)

## Verified live this audit (2026-12-11, browser console, logged-in session)
- **Available Credits: $85.41** (of $100; $14.59 used), expiry **December 28, 2026** (billing page line-item).
- Droplet `brain-tumor-research` (628527192): status **Offline** (console) + SSH timeout — double-verified OFF. It was powered on/off in sessions Dec 10–11; last shutdown via graceful SSH `poweroff`.
- Plan/price (verified Dec 10): gpu-mi300x1-192gb-devcloud, $1.99/GPU/hr, ATL1. Boot disk included; no volumes purchased.
- GPU/ROCm (verified Dec 10–11 on the actual instance): MI300X VF gfx942, 191 GB usable, ROCm 10.2, torch 2.15.0+rocm10.2.0 (py3.14 container), fwd/bwd/AMP/checkpoint-restore OK; 19 training runs + selective inference executed.
- Storage/network pricing: **NOT VERIFIED** (no tariff page fetched; no storage purchases made).

## Billing-while-off warning (quantified from billing snapshots)
Dec 10 on-time ≈2.4 h ($4.9) vs $13.25 total by Dec 11 AM ⇒ powered-off reservation ≈ $0.9/h inferred. Dec 11 session +$1.34 net by this audit's check ($14.59 total). Leaving the droplet off until Dec 28 expiry would burn ≈$0.9×24×17 ≈ $367 > remaining credit → auto-destroy at exhaustion (provider notice: destroyed after credit used, no payment method on file). **All artifacts (21 checkpoints, signals, metrics) are already pulled + hash-verified locally, so destroying now loses nothing.**

## Spending safeguards (standing)
- No power-on without explicit user approval + cost estimate (done for research inference session Dec 11).
- Single droplet only; reserve ≥$10 intended; alerts at $25/50/75/90 of $100.
- Shutdown via SSH `poweroff` when responsive (provider-recommended); console Turn Off only when SSH unreachable (used once under load; provider tries graceful first either way).

## Next actions (owner)
1. Confirm balance/expiry in console (done this audit ✓ — re-check before any future power-on).
2. **Destroy droplet** to stop reservation billing (data verified local) — or explicitly accept burn until Dec 28.
3. If ever powering on again: re-verify GPU/ROCm on the instance first (do not assume), estimate hours × $1.99, pull data, power off same session.
