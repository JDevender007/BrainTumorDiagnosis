# Critical Fixes (ranked, for approval — none implemented during this audit)

| # | Fix | Severity | Impact | Effort | Before Dec 26? |
|---|---|---|---|---|---|
| F1 | **Destroy droplet after owner confirms pull-back complete** (or accept ~$0.9/hr reservation burn until Dec 28 expiry/credit exhaustion → auto-destroy risk). All artifacts already local+verified. | HIGH (financial/data risk if credit exhausts while off) | Stops billing; eliminates destruction-before-pull risk (pull already done) | 2 min (console Destroy) | YES — owner decision |
| F2 | Verify temperature-scaling + selective-classification citations; add to references.bib or remove method-name attributions from manuscript §2 | MEDIUM | Reference integrity for submission | 30 min (Crossref/PubMed lookup) | YES |
| F3 | Pull cons_s44 probs_labels.npz (1 file) in next droplet session OR accept stored-only metrics with disclosure in manuscript table footnote | LOW | Completes 19/19 recomputation | 2 min if droplet powered; else document | Optional |
| F4 | Fold fig8/10/11/12 generation into `visualization/figures.py` (currently session temp scripts; outputs exist) | MEDIUM (reproducibility) | Figures regenerable from repo alone | 30–45 min | YES |
| F5 | Journal-format PDF (pandoc/LibreOffice + embedded figures) replacing reportlab text-only PDF | MEDIUM | Submission-ready artifact | 30 min once pandoc available | YES if tooling allows |
| F6 | Fill cover-letter author block; delete duplicated checkpoint copies (`outputs/pullback/checkpoints.tar.gz` 1.28 GB + pullback tree) to save disk | LOW | Hygiene | 5 min | YES |
| F7 | Extend dedup-subset metrics to all arms (local computation from pulled probs + overlap vector) | MEDIUM | Strengthens leakage reporting | 15 min local CPU | YES (no droplet needed) |
| F8 | (Optional) Full BraTS 200-case training via chunked upload (~15 GB compressed, ~2–3 h transfer at measured rates + ~1 h training) | MEDIUM | Upgrades BraTS from subset pilot to full protocol | Hours + ~$15–25 credit estimate | Only if owner approves spend |
| F9 | Clean-environment rerun (fresh venv: install → manifest → smoke → 1-epoch train → eval) | MEDIUM | Closes reproducibility PARTIAL | 1–2 h | If time permits |

## Explicitly NOT recommended
- Retraining BRISC arms to chase significance (differences are within noise; more seeds of same arms would not change conclusions materially and would burn credit).
- Claiming external validation from internal/Kaggle pools (overlap documented).
- Destroying droplet before owner confirms local pull-back verification (done Dec 11, but confirm first).
