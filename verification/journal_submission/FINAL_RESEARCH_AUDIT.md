# Final Research Audit (Phase 1 + Phase 7 roll-up) — 2026-12-11

Repo verified live: branch research/novelty-development (HEAD ab2c323 at phase start; this phase intentionally UNCOMMITTED per owner rule). Tests: 32 passed. Backups: backup/journal_submission_prep/ (TMI v1 + final manuscripts). Prior-phase Desktop copies absent at check — new copies Phase 8.

## Evidence verification (number_verification.json)
All headline values traced to source files, no discrepancies vs prior reports:
- Overlap 402/1,000 exactly (dedup_flags.npz sum); 61 exact pHash (leakage audit).
- MRRS (robustness_seed42_val.mrrs): ConvNeXt .840, attention .793, Swin .776, concat .761, reliability .743, ResNet .732, consistency .713, DenseNet-cls .695, EffNet .652.
- Corruption ECE: clean .0096, Gaussian-noise .6325, temp-scaled .5871 (reliability s42 val).
- DeLong: multitask AUC 1.000 saturated (z non-estimable); vs DenseNet-cls p=.4137 ns.
- ASSD (saved masks, patch64): WT 6.99, TC 11.08, ET 4.20 mm; HD95 WT 34.24, TC 43.41, ET 24.65 mm.
- BraTS STD patch96 aggregates WT .844/TC .724/ET .813; MDP .830/.705/.780 (brats_eval_test.json).
- Single-seed accs reliability .989/concat .985/DenseNet-cls .975 (metrics.json) — manuscript correctly uses 3-seed means ±SD, not these.

## Five title alternatives (accurate; primary = manuscript title)
1. (PRIMARY) Leakage-aware evaluation of joint brain tumor classification and segmentation under image degradation: pre-registered falsification of reliability gating, presence consistency, and disagreement-based abstention on BRISC 2025 with a BraTS 2024 pilot
2. Near-duplicate leakage in a paired brain-tumor benchmark: cluster-grouped splitting, de-duplicated reporting, and three falsified multitask hypotheses
3. When reliability signals fail: gated fusion, presence consistency, and disagreement abstention under corruption on BRISC 2025
4. Calibration and selective prediction under image corruption: clean-data certificates do not transfer in joint brain-tumor classification and segmentation
5. Multitask learning for brain tumor MRI under decontaminated evaluation: supported benefits (ensembles, entropy abstention, modality dropout) and unsupported mechanisms

None uses novel/state-of-the-art/superior/clinically reliable. No clinical-validation or external-generalization language anywhere (grep-checked in QA).

## Discrepancies found & disposition
- Prior manuscript §5.1 BraTS split "27/5/7" corrected to verified 27/6/6 (full patients) / 16/4/4 (subset) in new manuscript; original preserved untouched.
- Desktop copies from earlier phases not found at Phase-1 check (environment change/user cleanup) — regenerated Phase 8, verified by hash.
- Reference entries 21–23 in draft initially had truncated author names; completed from BibTeX records (Mosquera Rojas GE et al.; Zhao J & Li S; Zhu Z et al.).
