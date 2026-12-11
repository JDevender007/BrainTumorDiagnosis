# Section 9 — Loss-Function Research

Status: PARTIAL (all implemented losses verified; Boundary loss not implemented).

## Inventory (losses/losses.py, losses/research/proposed_losses.py)
| Loss | Implementation | Verified |
|---|---|---|
| Cross-entropy (+label smoothing, class weights option) | _cls_loss | tests finite/grad ✓ |
| Weighted CE | config option via class_weights | code ✓ (not headline) |
| Focal loss (γ=2, smoothing option) | FocalLoss | tests ✓ |
| Dice (binary, smoothed) / BCE / Dice+BCE | dice_bce_loss | empty-mask tests ✓ |
| Multiclass Dice+CE (3D) | multiclass_dice_ce | BraTS training ✓ |
| **Generalized Dice** | **generalized_dice_loss ADDED this phase** (Sudre weights from GT volumes; GT-absent classes excluded — documented) | tests: perfect→~0, absent-class finite, range [0,1] ✓ |
| Presence consistency | tumor_presence_consistency (both stop-grad directions; optional confidence weight) | agreement/disagreement tests ✓; noisy-OR saturation documented |
| Reliability loss | IoU>0.5 BCE in MultiTaskLoss2D (train-only target) | code ✓ (design critiqued §8) |
| Uncertainty weighting | weighting="uncertainty" learnable log-vars (Kendall) | backward finite test ✓ |
| Boundary loss | NOT IMPLEMENTED | gap P4 — no claim depends on it |

## Checks this phase
Gdims/reduction/masking inspected; new Generalized Dice tests in tests/test_master_completion_gaps.py (5 tests). Numerical stability: eps in denominators; empty-GT handled (both-empty Dice=1 convention in metrics, loss smoothing 1e-5). No large loss-comparison training run performed (would need justification+budget; P4).
Files changed: losses/losses.py (+generalized_dice_loss), tests/test_master_completion_gaps.py.
