import numpy as np
import torch

from losses.losses import MultiTaskLoss2D, dice_bce_loss, tumor_presence_consistency
from metrics.metrics import classification_report, compute_ece, risk_coverage, segmentation_2d_metrics


def test_dice_bce_empty_mask_finite():
    logits = torch.zeros(2, 1, 16, 16)
    mask = torch.zeros(2, 16, 16, dtype=torch.long)
    loss = dice_bce_loss(logits, mask)
    assert torch.isfinite(loss)


def test_consistency_perfect_agreement_low():
    # cls sure tumor (not no-tumor), seg sure fg everywhere -> presence both ~1
    cls = torch.tensor([[5.0, -5.0, -5.0, -5.0]])
    seg = torch.full((1, 1, 32, 32), 5.0)
    loss = tumor_presence_consistency(cls, seg, no_tumor_index=3)
    assert loss.item() < 0.05
    # disagreement: cls sure no-tumor, seg sure fg -> high loss
    cls2 = torch.tensor([[-5.0, -5.0, -5.0, 5.0]])
    loss2 = tumor_presence_consistency(cls2, seg, no_tumor_index=3)
    assert loss2.item() > loss.item() + 1.0


def test_multitask_loss_components():
    lossfn = MultiTaskLoss2D(consistency_weight=0.5, reliability_weight=0.1)
    outputs = {
        "logits": torch.randn(2, 4, requires_grad=True),
        "seg_logits": torch.randn(2, 1, 16, 16, requires_grad=True),
        "fg_prob": torch.rand(2, 1, 16, 16),
        "gate": torch.full((2, 1), 0.5),
    }
    labels = torch.tensor([0, 3])
    masks = torch.randint(0, 2, (2, 16, 16))
    out = lossfn(outputs, labels, masks)
    assert torch.isfinite(out["total"])
    assert out["total"].backward() is None


def test_metrics_known_values():
    y = np.array([0, 1, 2, 3, 0, 1])
    probs = np.eye(4)[y] * 0.9 + 0.025
    rep = classification_report(y, probs, ["a", "b", "c", "d"])
    assert rep["accuracy"] == 1.0
    assert rep["confusion_matrix"][0][0] == 2
    assert compute_ece(probs, y) < 0.2
    rc = risk_coverage(probs.max(1), np.ones(len(y), dtype=bool))
    assert rc["accuracy_at_coverage_0.50"] == 1.0


def test_seg_metrics_empty():
    pred = np.zeros((2, 8, 8), dtype=bool)
    gt = np.zeros((2, 8, 8), dtype=bool)
    m = segmentation_2d_metrics(pred, gt)
    assert m["dice_tumor_mean"] == 1.0
    assert m["empty_both_fraction"] == 1.0
