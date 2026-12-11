# Final Verification Report — BrainTumorDiagnosis (clean-slate project)

Date: 2026-12-11 · Auditor mode: independent, evidence-based, read-only (no project files edited; only this `verification/` tree created; no GPU training launched; droplet remained OFF; no credits spent)
Repository: `D:\BrainTumorDiagnosis`, branch `main`, HEAD `dfd8bd4238ca8967636857d64f690566dd17eda3` ("docs: cover letter results sentence…", 2026-12-11), working tree clean at audit start (104 tracked files).
Environment for audit: Python 3.13.14 (global), torch 2.11.0+cu128, RTX 3050 Laptop 4 GB. AMD droplet evidence is historical (verified 2026-12-10/11, see AMD report) — droplet was OFF throughout this audit.

## Executive summary
The project is a coherent, tested, config-driven research codebase whose headline BRISC results **recompute exactly** from saved predictions (18/18 locally testable runs, diff = 0.0), whose segmentation/MRRS/ensemble arithmetic verifies exactly, and whose statistics spot-checks reproduce. The central reliability-gate hypothesis is **honestly falsified by the project's own evidence** (MRRS 0.743 < concat 0.761 < attention 0.793; gate SD 0.007) and the manuscript now reports this. Principal residual risks are (1) inherent BRISC train↔test near-duplicate overlap (40.2%) making official-test absolutes optimistic — mitigated by de-duplicated reporting, (2) BraTS evidence at subset scale (24 cases, test n=4), (3) two literature citations deliberately excluded as unverified, and (4) submission polish (journal PDF formatting, author block, git push, droplet destroy decision).

**Readiness: READY AFTER MINOR FIXES** (see FINAL_READINESS_DECISION.md). Not unconditional READY FOR SUBMISSION.

## Scope & methods
Phases 1–17 executed in dependency order. Evidence artifacts in `verification/evidence/`: `inventory.json`, `env_models_checkpoints.json`, `metric_recomputation.json`, `leakage_recomputation.json`, `qc/` overlays, plus logs recorded in ENVIRONMENT_AUDIT.md. Test suite: `pytest tests -q -p no:cacheprovider` → **14 passed**. Model probes used `pretrained=False` (no weight downloads). Metrics recomputed offline from saved `probs/labels[/fg/masks]` files; nothing was retrained.

## Key answers
1. **Runs from clean environment?** PARTIAL — commands/entry points verified and executed on two real environments (local CUDA + AMD ROCm droplet, Dec 10–11); a from-scratch clean-env rerun was not performed during this audit (see REPRODUCIBILITY_CHECKLIST).
2. **Datasets correctly identified/documented/separated?** PASS for BRISC/BraTS separation and roles; PARTIAL for licenses (BRISC CC-BY verified; BraTS local-copy licence/access undocumented in repo).
3. **Leakage/split problems?** Train/val cluster-grouped with verified zero cluster spanning; **official train↔test near-dup overlap 40.2% is inherent to BRISC's official split** (HIGH for absolute claims, handled by dedup reporting). No patient-level claim for BRISC (correctly). BraTS patient overlap recomputed = 0.
4. **Models match stated architectures?** PASS for implemented models (probes + param counts + checkpoint loads). ViT-B/16 and SimCLR are **not implemented** (documented exclusions, not hidden).
5. **Training/selection/testing correct?** PASS — selection on validation macro-F1 only (trainer code), test evaluated via separate CLI after training; resume exercised twice in practice (power-off interruptions).
6. **Metrics reproducible from saved predictions?** PASS — exact recomputation for 18/19 BRISC runs (cons_s44 prediction file not yet pulled locally; its stored metrics are consistent with the pulled pattern but recompute is pending — NOT VERIFIED for that one run).
7. **Suitable classification/segmentation metrics?** PASS — full suite incl. per-class, AUC/AP, MCC/κ, ECE/Brier/NLL; Dice/IoU/sens/spec/precision + empty-mask handling; BraTS WT/TC/ET Dice+HD95 arithmetic verified (mask-level recompute not possible: BraTS prediction masks not saved — PARTIAL).
8. **Uncertainty/calibration/explainability/robustness/external claims supported?** Uncertainty/calibration arithmetic PASS (exact); explainability PARTIAL (n=59 first-slice subset, lift 1.83×); robustness PASS arithmetic/protocol with shot-noise determinism bug found+fixed pre-audit and verified; **no external-validation claim is made** (correctly) — dedup subset only.
9. **Novelty distinct?** PARTIAL — narrowed, honest framing: contributions are protocol + evaluation + falsified-gate negative result + selective prediction; no architecture-novelty claim survives contact with prior art, and the manuscript does not make one.
10. **Reproducible & manuscript-ready?** PARTIAL → READY AFTER MINOR FIXES (see decision file).
11. **Must fix before Dec 26:** verify 2 citations; pull cons_s44 predictions & recompute; journal PDF formatting; author block; destroy-or-keep droplet decision (reservation billing while off); optional BraTS full run.

## Limitations of this audit
- AMD account balance not re-verified (browser logged out; last verified 2026-12-11: $86.75 available before that day's session).
- BraTS mask-level metric recomputation impossible (predictions not persisted; only aggregates + per-case Dice in JSON).
- MC-dropout raw stochastic passes not persisted; AUROC values verified for internal arithmetic consistency only insofar as stored summaries allow.
- Clean-environment reinstall not executed (would take >1 h and downloads; documented commands were executed on the two existing environments).
