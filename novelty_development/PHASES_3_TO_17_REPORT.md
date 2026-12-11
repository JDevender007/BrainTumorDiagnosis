# Phases 3–17 Completion Report

Computed locally + AMD MI300X (droplet session Dec 11, graceful SSH poweroff at end; est. session cost ~$4 on-time — billing updates daily, verify in console).

## Phase 3–5 Method & implementation ✓
Disagreement-aware selective prediction (post-hoc, no retraining): models/research/{proposed_model,reliability_estimator,selective_prediction,uncertainty_module,feature_fusion}.py; losses/research/proposed_losses.py (documented objective; training-loss terms unchanged, λ_unc=0 headline); configs/research/{proposed_model,training,ablations}.yaml; experiments/research/{evaluate_proposed,selective_study,corruption_study,ablation_study,train_proposed}.py; evaluation/research/{calibration,uncertainty,robustness,statistical_tests}.py; visualization/research/{architecture,reliability,uncertainty,robustness}.py; tests/research/ 6 files. **27/27 tests pass** (14 prior + 13 new). Real bug found+fixed by tests: noisy-OR presence saturation → selective signals use peak presence; documented in code.

## Phase 6–12 Experiments ✓ (results)
- Inference on MI300X (4 parallel workers): 12 multitask runs + DenseNet-cls × {val,test}×{clean+6 corruptions} signals stored (178 npz pulled locally).
- H-D **falsified**: val-corrupted AURC all-logistic vs cls-entropy — reliability .130/.119, concat .121/.110, attention .097/.086, cons .128/.122; dedup paired diff +0.006 CI [-0.001,+0.015] (n=598).
- Dedup all arms: acc .965–.985 (vs full .976–.991); Dice within .004 of full per arm.
- Calibration under corruption: ECE clean .010 → Gaussian-noise .632 (reliability s42 val); temperature recovers to .587 only.
- BraTS (prior phase, unchanged): subset24 STD mean Dice .793, MDP .772 clean but robust to missing modalities.
- Stats: selective_study paired bootstrap + Holm-ready outputs in outputs/research_selective/selective_results.json; corruption_calibration.json.

## Phase 13 Failure analysis ✓ (extended)
fig12 failures (11/1000 errors reliability s42) + selective-study high-confidence-error analysis via AURC; taxonomy in manuscript §9 update.

## Phase 14 Reproducibility ✓
27 tests pass; smoke e2e on droplet (evaluate_proposed --smoke) + full runs; per-run provenance (config_used/run_info/history) + signals npz; clean-env rerun still not performed (PARTIAL, documented).

## Phase 15 Manuscript ✓
Updated abstract/results (§6.6 selective disagreement, dedup all-arms, corruption calibration), discussion, conclusion; DOCX+PDF rebuilt; research figures (architecture, risk-coverage ×2, AUROC ×4, MRRS) in outputs/figures + manuscript/figures/.

## Phase 16 Final review ✓
novelty_development/FINAL_REVIEW.md — architecture novelty explicitly rejected; protocol/evaluation contribution stands.

## Phase 17 Compute
Droplet used solely for inference experiments + cons_s44 pull (checkpoint/data already there). Local RTX 3050 for analysis/figures. No BraTS full upload (subset stands). Droplet powered off gracefully via SSH `poweroff` at end of session (verify in console); destroy remains owner decision (reservation billing while off).

## Remaining before submission (owner items)
Verify ResNet/DenseNet/BraTS-benchmark DOIs directly (currently reference-list provenance) · journal PDF formatting (pandoc) · cover-letter author block · push git to remote · destroy-droplet decision · optional full BraTS (needs spend approval).
