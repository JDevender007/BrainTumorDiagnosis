# Novelty Analysis

Date: 2026-12-10. Based on the verified spine in `literature_database.csv`.
This analysis is deliberately conservative: components that are standard
practice are labelled as such, and the contribution is framed around
measurement protocol + falsifiable reliability hypotheses rather than
architecture novelty claims.

## Component-by-component assessment

| Component in this project | Prior art status | Claim made here |
|---|---|---|
| Shared DenseNet-121 encoder, U-Net decoder, MLP heads | Standard (U-Net; nnU-Net lineage) | None. Baseline infrastructure. |
| Soft predicted-mask pooling into classifier (stop-grad option) | Mask-guided pooling exists in various forms; historical version of this repo never actually passed a mask (see research_audit) | Implementation correctness claim only: the mask is consumed in forward and ablated. |
| Reliability gate (entropy + fg-mass + disagreement + quality proxies) | Uncertainty/attention-conditioned fusion is an established family; seg-entropy-conditioned modulation specifically has precedent (including an untested prototype in the predecessor project) | Narrow, falsifiable claim: explicit *disagreement* + quality signals improve robustness retention/selective risk under corruption vs concat and free attention, at matched clean performance. To be withdrawn if E08/E11 disconfirm. |
| Tumor-presence consistency loss | Cross-task consistency is established; type-vs-region KL alignment is semantically invalid for BRISC/BraTS label spaces | Correctness claim: presence-space alignment with empty-mask semantics, ablated on/off multi-seed, negative transfer reported if present. |
| MC dropout / deep ensemble / temperature scaling / risk–coverage | Established methods (Gal 2016; Lakshminarayanan 2017; Guo 2017 [VERIFY]) | No method novelty. Claim is their paired, decontaminated evaluation under corruption on BRISC. |
| Near-duplicate-cluster split for BRISC + official-test-once protocol | Group-aware splitting is standard good practice; rarely applied/reported in applied BRISC/Kaggle papers | Methodological contribution: quantified near-dup structure (3,311 clusters / 5,000 train images, largest cluster 103) and a reusable manifest. |
| BraTS modality ablation of a standalone 3D U-Net | Standard stress test | Measurement claim only (per-region Dice/HD95 under zeroed modalities). |

## Closest-prior-work risks (honest)

1. If a reviewer finds disagreement-gated fusion equivalent to prior
   uncertainty-gating work, C1 collapses to an evaluation contribution.
   Mitigation: pre-registered falsification criteria (below) and framing the
   paper around the robustness/selective endpoints + decontamination protocol.
2. BRISC benchmark numbers in the dataset paper use standard models/splits;
   our cluster-split numbers will likely be lower. That gap is itself a
   finding (leakage inflation), reported as such, not hidden.
3. Temperature scaling and selective-classification citations must be
   verified before submission (`[VERIFY]` rows excluded from `.bib`).

## Falsification criteria (fixed before seeing test results)

- C1 supported only if reliability fusion beats BOTH concat and attention on
  (a) MRRS under corruptions and (b) AURC/selective risk, with paired
  bootstrap 95% CI (image/cluster unit) excluding 0, averaged over ≥3 seeds.
  Clean-accuracy superiority is NOT required and not claimed separately.
- C2 supported only if consistency-on improves or does not harm both tasks
  (multi-seed CIs); harm = negative transfer, reported.
- Any result that holds on full external sets but vanishes after
  de-duplication is reported as contamination-explained.

## Title check

"Reliability-Aware Multi-Task Learning for Brain Tumor Classification and
Segmentation under Distribution Shift and Image Degradation" is retained
provisionally. It is defensible only under the narrowed claims above;
if C1/C2 are disconfirmed, the honest fallback title frames the work as a
decontaminated robustness/selective-prediction study with negative
architecture results.
