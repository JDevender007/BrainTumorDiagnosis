import torch

from losses.research.proposed_losses import presence_consistency_loss, uncertainty_weighted_total
from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet


def test_presence_consistency_gradient():
    cls = torch.randn(2, 4, requires_grad=True)
    seg = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = presence_consistency_loss(cls, seg)
    loss.backward()
    assert cls.grad is not None and torch.isfinite(cls.grad).all()
    assert seg.grad is not None and torch.isfinite(seg.grad).all()


def test_uncertainty_weighted_total():
    losses = {"cls": torch.tensor(1.0, requires_grad=True), "seg": torch.tensor(2.0, requires_grad=True)}
    log_vars = {"cls": torch.tensor(0.0, requires_grad=True), "seg": torch.tensor(0.5, requires_grad=True)}
    total = uncertainty_weighted_total(losses, log_vars)
    total.backward()
    assert torch.isfinite(total)


def test_multitask_backward_finite():
    m = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="lightweight"))
    out = m(torch.randn(2, 3, 224, 224))
    loss = out["logits"].sum() + out["seg_logits"].sum()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
