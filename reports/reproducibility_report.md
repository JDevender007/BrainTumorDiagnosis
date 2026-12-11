# Reproducibility Report

Environments: global Python 3.13.14 torch CUDA (RTX 3050) + clean venv D:\bt_clean_env_test (torch 2.15.0+cpu) both pass 32 tests; historical headline runs also on AMD MI300X ROCm (droplet destroyed per owner; records preserved). Lockfile: verification/journal_submission/requirements-lock.txt (clean-venv freeze).
Experiment records: per-run run_info.json/config_used.yaml/histories (11/19 pulled; all checkpoints+metrics local), split manifests tracked with hashes, checkpoint SHA registry verification/evidence/env_models_checkpoints.json. New CUGE feasibility run: outputs/architecture_development/feasibility_2026-12-11/{feasibility_results.json, *_feasibility.pt} with protocol recorded in-file.
Registry: generated reports/experiment_registry.csv this phase from outputs/runs (experiment_id, checkpoint/metrics presence). Seeds fixed per run; nondeterminism caveats documented (GPU atomics, warn-only determinism on droplet).
Gaps: 8 training histories droplet-only (regenerable); BraTS droplet masks not persisted (local recompute labelled); MC raw passes historical gap (export procedure exists); pretrained-weight download needs network on target machine.
