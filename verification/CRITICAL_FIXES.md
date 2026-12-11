# Critical Fixes (second audit — ranked; none implemented during this audit)

| # | Fix | Severity | Impact | Effort | Before Dec 26? |
|---|---|---|---|---|---|
| F1 | **Destroy droplet** (owner decision). All artifacts pulled+verified locally (21 ckpts hash-matched, signals/metrics local). Stops ~$0.9/hr reservation billing that would otherwise exhaust credit (~4 days) and auto-destroy. | HIGH (financial) | Preserves remaining ~$85 credit value; zero data risk now | 2 min console Destroy | YES — owner word needed |
| F2 | Directly verify ResNet (10.1109/CVPR.2016.90), DenseNet (10.1109/CVPR.2017.243), BraTS-benchmark (10.1109/TMI.2014.2377694) DOIs via Crossref (currently reference-list provenance; direct fetch was 429 at build time) | MEDIUM | Reference integrity | 15 min | YES |
| F3 | Journal-formatted PDF (pandoc/LibreOffice, embedded figures) replacing reportlab text-only PDF; fill cover-letter author block | MEDIUM | Submission-ready artifact | 30–60 min once tooling available | YES |
| F4 | Fold fig8/10/11/12 + research-figure generators into `visualization/figures.py` (currently session temp scripts; outputs exist in outputs/figures + manuscript/figures) | MEDIUM | Figures regenerable from repo alone | 30–45 min | YES |
| F5 | Delete duplicated pullback tar/copies (`outputs/pullback/checkpoints.tar.gz` 1.28 GB + nested copies) after sign-off | LOW | Disk hygiene | 5 min | YES |
| F6 | (Optional) Full BraTS 200-case training: chunked upload (~15 GB compressed at measured ~0.3 MB/s ≈ many hours) + training — **needs explicit spend approval + cost estimate first**; subset protocol identical | MEDIUM | Upgrades BraTS from pilot (n=4 test) to full | Hours + est. $15–30 credit | Only if owner approves |
| F7 | Clean-environment rerun (fresh venv: install → manifests → smoke → 1-epoch train → eval) | MEDIUM | Closes reproducibility PARTIAL | 1–2 h | If time permits |

## Explicitly NOT recommended
- Retraining BRISC arms (results sufficient; differences are noise-level and honestly reported).
- Powering droplet on for any remaining item except F6 (all needed artifacts already local).
- Upgrading any claim (external validation, patient-level BRISC, clinical) — none supported.
