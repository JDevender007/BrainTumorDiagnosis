# Medium Protocol Results — CUGE vs Ablations (2026-12-11, local RTX 3050)

Location note: project moved during this phase D:\BrainTumorDiagnosis → D:\Projects\BrainTumorDiagnosis (user instruction). Historical reports citing the old path remain accurate as history; all paths below are relative to current root.

Protocol: full cluster-train 3,499 / val 750 / test_local 751; pretrained DenseNet121; 8 epochs; batch16; AdamW 3e-4 cosine; gaussian noise σ0.5 (normalized space) on 50% of train batches (all arms); best-val-accuracy checkpoint; single seed 42. Artifacts: outputs/architecture_development/medium_2026-12-11/{cuge,concat,noexchange}_medium.{json,pt}. Script: experiments/architecture_development/train_cuge_medium.py.

| Arm | Best val acc | Val Gaussian-noise acc | Test-local clean acc | Val Dice | Params |
|---|---|---|---|---|---|
| CUGE (full) | 0.715 | 0.813 | 0.732 | 0.563 | 17.05M |
| CUGE no-exchange (ablation) | 0.823 | 0.912 | 0.806 | 0.606 | 17.05M |
| Concat (existing baseline) | 0.807 | 0.893 | 0.819 | 0.569 | 18.24M |

## Honest interpretation
- **H-CUGE (utility-gated spatial exchange improves over uniform/no-exchange and concat): HYPOTHESIS NOT SUPPORTED at medium protocol.** CUGE-full trails both its own no-exchange ablation (−0.108 val) and concat (−0.092 val). Removing the exchange mechanisms improves val/test-local accuracy and Dice — the proposed interaction is harmful-to-neutral here, mirroring the earlier global-gate falsification.
- Caveats (do not rescue the claim): single seed; training unstable in all arms (val acc swings 0.28–0.82 across epochs; best epoch = 4 for all arms, suggesting lr/corruption schedule too aggressive for 8-epoch budget); val-Gaussian > val-clean in all arms (noise-augmented training distribution matches noisy eval; eval noise unseeded per pass). These caveats limit strength of the negative too — a longer, tuned, multi-seed protocol could differ, but burden of proof remains unmet.
- Gaussian-noise eval exceeding clean eval is an artifact of matched corruption training, NOT robustness superiority evidence.

## Status update
Novel architecture remains PARTIALLY VERIFIED (implemented/tested/feasibility+medium executed) with medium-protocol result NEGATIVE. No superiority/novelty claim is made. Any revival requires: lower corruption rate or curriculum, lr tuning on validation only, ≥3 seeds, full 30-epoch protocol — est. ~30 GPU-h. Recommendation: deprioritize CUGE revival; resources better spent on full BraTS + external validation (evaluation contributions already supported).
