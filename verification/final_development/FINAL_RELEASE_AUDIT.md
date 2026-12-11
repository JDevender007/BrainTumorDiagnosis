# Final Release Audit (Phase 0/17 roll-up)

Date: 2026-12-11 · Branch research/novelty-development · Git bundle backup: backup/final_development/repo_3f62c53.bundle (verify OK) + D:\BrainTumorDiagnosis_backup_20261211.bundle.

| Artifact group | Location | Status |
|---|---|---|
| Code (models/datasets/losses/training/evaluation/experiments/visualization/tests) | repo | 27 tests pass (global + clean venv) |
| Configs | configs/ (+research/) | 7 YAML, protocol-identical across arms |
| Manifests | data/splits/*.json (tracked) | cluster integrity 0 spans; BraTS 0 patient violations |
| Checkpoints | outputs/runs/*/best.pt (22) | pulled, hash-registered, load-verified |
| Predictions/metrics | outputs/runs/*/eval_* (19×2), probs_labels 19/19 | recompute exact 19/19 |
| Selective/robustness | outputs/selective/*.json, outputs/research_selective/*.npz (183) | aggregates exact; H-D falsified preserved |
| BraTS | outputs/runs/brats_subset_*/brats_eval_test.json + local masks outputs/brats_local/pred_masks_std | arithmetic exact; masks now saved (patch64 local) |
| Figures | outputs/figures/ + manuscript/figures/ (PDF+PNG) | regenerated from consolidated generators |
| Manuscript package | manuscript/final/ (md/docx/pdf 13pp) | built; journal template pending selection |
| Literature | literature/ (matrix 26 records, bib 28 verified) | 3 DOIs direct-verified this phase |
| Verification trail | verification/ (14 reports + evidence) + verification/final_development/ (18 reports) | this audit |
| Cloud | droplet DESTROYED per owner instruction (console verified gone) | $85.41 credit last verified, exp. Dec 28 2026; no further burn |

Untracked intentionally: backup/ (bundles — local recovery material, not committed), outputs/ + data/ (gitignored artifacts/datasets).
Secrets scan: clean. Large tracked files: max 3.5 MB (final PDF) ✓ GitHub-safe.
