# Evidence Index

## This phase (new)
- verification/master_completion/BASELINE_2026-12-11.md
- verification/master_completion/evidence/master_evidence.json (BraTS ASSD/HD95 + DeLong)
- verification/master_completion/evidence/gradcampp_faithfulness.json (GC 3.01× vs GC++ 2.05×, n=24)
- verification/master_completion/EXPERIMENT_COVERAGE_MATRIX.csv (22 runs)
- verification/master_completion/24_SECTION_COMPLETION_MATRIX.csv/.md
- Code: metrics/metrics.py (assd, hd95 fix) · losses/losses.py (generalized_dice_loss) · models/baselines.py (ViTClassifier) · evaluation/explainability.py (GC++/IG/occlusion) · evaluation/statistics.py (delong_test) · tests/test_master_completion_gaps.py (5 tests)
- Reports: section_01..24, MASTER_COMPLETION_REPORT, + 15 Part-IV companions in this dir

## Prior verified evidence (unchanged)
- verification/evidence/metric_recomputation.json (19/19 exact) · env_models_checkpoints.json (hashes)
- verification/submission_release/evidence/brats_mask_recompute.json (diff 0.0)
- outputs/: runs/*/metrics.json, selective/*.json, research_selective/selective_results.json+corruption_calibration.json, statistics/statistics.json, tables/*.md, figures/
- verification/final_development/*.md (18 audits incl. DOI_VERIFICATION, CLEAN_ENVIRONMENT)
