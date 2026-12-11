# Section 8 — Proposed Architecture

Status: PARTIAL (diagnosis complete; no revised architecture implemented — evidence does not justify added complexity).

## Implemented (verified by probes/tests, 22 checkpoints load strict)
- ReliabilityGatedMultiTaskNet (models/multitask.py, fusions in models/fusion.py): shared encoder (DenseNet121 default) → UNet seg decoder → predicted fg_prob (stop-grad configurable) pooled with encoder features; gate signals = [cls confidence/entropy, seg presence (noisy-OR), cross-task disagreement (preliminary head)] → MLP gate weights seg-feature contribution. 18,433,966 params (reliability); concat 18,236,105; attention 18,236,619.
- Math vs code: gate = sigmoid(MLP(signals)); fused = pooled + gate⊙seg_pooled (reliability) / concat / attention-pooling. Verified against code + RESEARCH_DESIGN docs. Selective signals use peak presence while gate/consistency use noisy-OR presence — both documented; saturation caveat in losses/research/proposed_losses.py.
- No GT mask / no label / no metadata input at inference (forward x only) ✓.

## Why reliability underperformed (evidence-based diagnosis)
1. Gate collapsed near-constant (gate-value logs in selective evals) — signal too weak/saturated (noisy-OR saturates at 1.0 for almost all tumor slices).
2. Reliability target (IoU>0.5 BCE) makes gate predict "mask already good" rather than "seg features useful for cls" — misaligned supervision (docs/RELIABILITY_DIAGNOSIS.md).
3. Results: acc concat .9873±.0032 ≥ cons .9863 ≥ reliability .9857 ≥ attention .9800; MRRS reliability worst among multitask (.743). Differences ns after Holm.

## Alternatives compared
Concat (best acc), attention (best MRRS among multitask .793 but lower acc), consistency (uniformity loss on Model B; neutral). SelectiveMultitaskModel wrap adds signals/abstention with 0 extra trainable params.

## Decision
NO new architecture implemented this phase: evidence shows simpler concat ≥ complex gating; adding complexity without a corruption-outcome-trained estimator would repeat the falsified design. Future (P4): retrain gate against downstream cls-loss reduction under corruption. TumorAwareMultiTaskNet = predecessor, archived/not reused.
