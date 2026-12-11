import torch

from losses.research.proposed_losses import presence_consistency_loss


def test_presence_consistency_agreement_low_disagreement_high():
    seg_fg = torch.full((1, 1, 32, 32), 5.0)  # presence ~1
    cls_tumor = torch.tensor([[5.0, -5.0, -5.0, -5.0]])  # p(NoTumor)~0 -> p_tumor~1
    cls_notumor = torch.tensor([[-5.0, -5.0, -5.0, 5.0]])
    lo = presence_consistency_loss(cls_tumor, seg_fg)
    hi = presence_consistency_loss(cls_notumor, seg_fg)
    assert lo.item() < 0.05
    assert hi.item() > lo.item() + 1.0


def test_presence_consistency_empty_seg():
    # Trained empty predictions reach logits << -5 (fg ~ 1e-6); noisy-OR presence then ~0.
    # NOTE: at logit=-5 (fg~0.007 diffuse) noisy-OR over 784 cells saturates toward 1 —
    # a known limitation of the training-loss presence definition (see proposed_losses docstring);
    # selective signals therefore use peak presence instead.
    seg_empty = torch.full((1, 1, 32, 32), -15.0)
    cls_notumor = torch.tensor([[-5.0, -5.0, -5.0, 5.0]])
    loss = presence_consistency_loss(cls_notumor, seg_empty)
    assert torch.isfinite(loss) and loss.item() < 0.05
