# Uncertainty Final Audit

Evidence: outputs/selective/*.json (9 groups), outputs/research_selective/selective_results.json + corruption_calibration.json, verification/evidence/metric_recomputation.json (MRRS/ensemble/temperature arithmetic exact).

## Verified implementations
- **MC Dropout:** T=10 in selective_eval (passes=20 configured in selective_study? — selective_eval mc_passes default 20; selective_results mc_dropout_seed42_val) with BatchNorm-eval + dropout-only reactivation (models/multitask.predict_mc; predecessor BN bug fixed and documented). Entropy/MI formulas unit-verified (test_mc_dropout_bn_eval).
- **Deep ensembles:** 3-seed mean probs per arm; recomputed exact (reliability ens acc .987, ECE .00618).
- **Temperature scaling:** fitted on validation pseudo-logits (log-probs) only, applied after ensembling; recomputed ECE exact.
- **Selective prediction:** risk-coverage/AURC/selective-risk@80/90/95 from stored signals; thresholds from validation quantiles only (selective_study.py code-audited).
- **Cross-task disagreement (new):** peak-presence based; val-corrupted AURC all-logistic vs cls-entropy alone worse in all 4 multitask arms (.130/.119, .121/.110, .097/.086, .128/.122); dedup paired diff +0.006 CI [-0.001,+0.015] — **H-D falsified, preserved as negative result** (extends MELBA-2026 composite negative to corruption regime).

## Limitations (documented, not hidden)
- Raw MC stochastic passes not persisted → MC AUROC values verified only for internal consistency (stored summaries), not independently regenerable sample-by-sample.
- Selective thresholds/coverage are validation-derived; test selective metrics are evaluation-only ✓.
- No clinical-safety claim from abstention metrics anywhere in manuscript.
- Uncertainty under corruption: ECE explodes (.010→.632 Gaussian noise) and temperature does not restore it (.587) — reported in corruption_calibration.json + manuscript §9 update.
