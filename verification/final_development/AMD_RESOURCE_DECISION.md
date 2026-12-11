# AMD Resource Decision (F1) — prepared for owner approval, NOT executed

## Local backup verification (all required artifacts present locally)
- Checkpoints: 22 `best.pt` in `outputs/runs/` (19 BRISC + 2 BraTS-subset + 1 BraTS smoke), 1,396 MB total; SHA-256 registry in `verification/evidence/env_models_checkpoints.json`; spot-hash re-verified identical this phase; all load OK.
- Predictions: probs_labels.npz for 18/19 BRISC runs + cons_s44 pulled Dec 11 (19/19 metrics recomputed exact); full predictions.npz (fg/masks) for reliability_s42; research signals 183 npz files.
- Metrics/logs: official+val metrics.json 19/19 each; selective JSONs 9/9; statistics.json (36 comparisons); training histories pulled for 11/19 runs (remaining 8 histories + queue logs exist only on droplet — regenerable/non-critical, not needed for any remaining task).
- Code/docs: git bundle backups (`backup/final_development/repo_3f62c53.bundle` verified OK; earlier bundle at 59ef3b2).

## Remote-only files (would be lost on destroy)
Droplet disk holds duplicates of everything above plus: queue/worker logs, BraTS train logs, last.pt resume states, full predictions.npz for 18 runs (fg maps; probs already local — fg regenerable from local checkpoints), research_code.zip. **No unique irreplaceable artifact identified.** BRISC dataset copy on droplet (277 MB) is re-downloadable from its public source; BraTS subset24 (861 MB gz uploaded) is re-creatable from local full BraTS copy.

## Billing evidence
- Last live-verified (2026-12-11, second audit): **Available Credits $85.41**, expiry **2026-12-28**.
- Droplet price $1.99/GPU/hr on-time; powered-off reservation inferred ~$0.9/hr from billing snapshots ($13.25 used by Dec 11 AM vs ~$4.9 on-time Dec 10). Exact off-tariff NOT verified (no storage tariff page fetched).
- Current status this phase: droplet **OFF** (SSH timeout re-verified; console Offline at last check). OFF ≠ $0: reservation billing continues until destroy or credit exhaustion (then provider destroys droplet — same endpoint, but uncontrolled timing).
- Estimated burn if left off until Dec 26: ~15 days × 24 h × ~$0.9 ≈ $324 > remaining credit → credit exhausts in ~4 days, droplet auto-destroyed, remaining credit value lost (it expires Dec 28 anyway).

## Exact consequences of destruction
- Stops ALL billing immediately; remaining credit ($85.41 at last check, minus accrual since) becomes unusable but also un-burnable — it expires Dec 28 regardless.
- Droplet disk (incl. remote-only logs listed above) permanently deleted. Local artifacts unaffected.
- Droplet IP/hostname released; re-creation would need new instance + re-upload (possible anytime credit remains).

## Recommendation (awaiting explicit approval — NOT executed)
Destroy the droplet now that pull-back is verified. Alternative accepted if owner prefers: leave off and accept auto-destroy at credit exhaustion (~4 days) with the remote-only losses listed above. **No deletion performed in this phase.**
