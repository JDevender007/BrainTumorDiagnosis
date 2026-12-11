# Section 1 — Research Architecture & Project Governance

Status: COMPLETE (audit). Evidence: BASELINE_2026-12-11.md; verification/final_development/INITIAL_STATE.md; 32 tests pass.

## Responsibility map (verified in code)
| Responsibility | Module(s) | Verified |
|---|---|---|
| Dataset handling | datasets/brisc.py, datasets/brats.py, datasets/phash.py, datasets/corruptions.py | cluster manifest 0 spans; overlays |
| Preprocessing | datasets (paired resize/interpolation), BraTS per-case z-score | METHODOLOGY_VALIDATION |
| Classification | models/encoders.py, models/baselines.py (+ViTClassifier added this phase) | probes + tests |
| Segmentation | models/multitask.py (UNet decoder), models/unet3d.py | fwd/bwd probes |
| Multimodal learning | BraTS 4-channel UNet3D; modality dropout training | brats_subset runs |
| Reliability estimation | models/research/reliability_estimator.py, fusion gate | tested; hypothesis falsified |
| Uncertainty | models/research/uncertainty_module.py (MC), selective signals | tests |
| Calibration | evaluation/research/calibration.py (temperature) | recomputed exact |
| Selective prediction | models/research/selective_prediction.py, experiments/research/evaluate_proposed.py | selective_results.json |
| Explainability | evaluation/explainability.py (GC, GC++, IG, occlusion) | faithfulness executed |
| Robustness | datasets/corruptions.py, evaluation/robustness.py | 30-cell sweep |
| Statistics | evaluation/statistics.py (+DeLong added), evaluation/research/statistical_tests.py | tests |
| Experiment mgmt | configs/*.yaml, training/trainer.py, outputs/runs/*/run_info | histories |
| Reproducibility | reproducibility/, verification/evidence/, git bundles | FINAL reports |
| Manuscript gen | manuscript/build_docx.py, manuscript/build_final_pdf.py | final/ package |

## Gaps found
- TumorAwareMultiTaskNet (predecessor name) superseded by ReliabilityGatedMultiTaskNet; archived, not reused — governance note, not a defect.
- explainability/ and research/ as top-level dirs do not exist; functions live in evaluation/ and models/research/ — established paths preserved (Section 21).
- No missing responsibility requiring new module this phase. Changes this phase: added metrics/losses/models/evaluation functions + tests (Sections 9,10,14,15,16).

## Governance rules enforced
Preserve results; no overwrite; new experiment IDs; approval gates for destructive/spend/push (none taken).
