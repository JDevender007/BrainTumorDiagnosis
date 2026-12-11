# Results & Statistics Audit

Per-table traceability (metric/model/dataset/split/n/estimate/test/source). Full numbers: see number_verification.json + manuscript Tables 1–3.

## Table 1 — BRISC main (official test n=1,000; dedup companion n=598)
Accuracy/macro-F1/ECE/Brier/Dice per arm from outputs/runs/*/eval_official_test/metrics.json (19/19 recompute exact, diff 0.0); 3-seed means reliability .9857±.0035, concat .9873±.0032, consistency .9863±.0038, attention .9800±.0035, DenseNet-cls .9770±.0035. Tests: McNemar exact + 2,000× paired bootstrap (image unit), Holm over 36; multitask-vs-cls p=0.0013 survives; fusion-vs-fusion ns (p=0.39/0.092→1.0/1.0). Never mix full-test and dedup values in one cell — manuscript keeps them in separate sentences/tables.

## Table 2 — BraTS subset (test n=4 cases; patch96 primary, patch64 labelled recompute)
WT/TC/ET Dice + HD95 (mm, 1mm isotropic): STD .844/.724/.813, HD95 19.0/33.6/3.2; MDP .830/.705/.780. ASSD (patch64 saved masks): WT 6.99/TC 11.08/ET 4.20 mm. Arithmetic exact; mask-level recompute diff 0.0. n=4 → no CIs/significance claimed.

## Table 3 — Robustness/selective/calibration (validation unless stated)
MRRS ranking above (source outputs/selective/*/robustness_seed42_val.mrrs, recomputed exact). AURC val-corrupted all-signals vs cls-entropy per arm (selective_results.json); dedup paired diff +0.006 CI[-0.001,0.015]. Calibration: clean ECE ~0.010, Gaussian-noise 0.632, temp 0.587 (corruption_calibration.json) — clean vs corrupted always distinguished.

## DeLong (reported accurately)
Tumor-vs-not AUC = 1.000 for reliability/concat/attention → placement variance zero → z non-estimable (NaN), NOT "no difference proven equal" but "difference non-estimable at ceiling". Vs DenseNet-cls: AUC 1.000 vs 0.99998, p=0.41 ns. Manuscript §Statistical analysis states this verbatim; no superiority claimed.

## Segmentation reporting rules enforced
WT/TC/ET separate always; ASSD/HD95 in mm with spacing stated; BRISC Dice with both-empty convention + empty fractions in supplement artifacts; dedup Dice within .004/arm.

## Forbidden-claim scan
Manuscript grep: novel (only in negated/title-alternative contexts — primary title avoids), state-of-the-art 0, superior only negated ("no superiority claimed"), clinically validated 0, patient-independent 0 (only "no patient-level claims"). Sample sizes attached to every Grad-CAM claim (n=119 random; n=24 GC++; first-59 disclosed).
