"""CUGE architecture tests (Master R&D Phase 3): shapes, ablations, utility target, grads."""
import torch
import torch.nn.functional as F

from models.research.cuge_model import CUGEConfig, CUGEModel, cuge_loss


def _model(**kw):
    torch.manual_seed(0)
    return CUGEModel(CUGEConfig(backbone="densenet121", pretrained=False, **kw))


def test_cuge_forward_shapes():
    m = _model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = m(x)
    assert out["logits"].shape == (2, 4)
    assert out["seg_logits"].shape == (2, 1, 64, 64)
    assert out["exchange_weights"].shape[1] == 1
    assert out["uncertainty_map"].min() >= 0.0 and out["uncertainty_map"].max() <= 1.0001
    assert out["utility_logit"].shape == (2,)
    assert ((out["exchange_weights"] >= 0) & (out["exchange_weights"] <= 1)).all()


def test_cuge_ablations_forward():
    x = torch.randn(1, 3, 64, 64)
    for kw in ({"use_exchange": False}, {"use_uncertainty": False}, {"use_exchange": False, "use_uncertainty": False}):
        m = _model(**kw).eval()
        with torch.no_grad():
            out = m(x)
        assert out["logits"].shape == (1, 4)
        if not kw.get("use_exchange", True):
            assert torch.allclose(out["exchange_weights"], torch.ones_like(out["exchange_weights"]))


def test_cuge_loss_and_utility_target_range():
    m = _model()
    x = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 3])
    masks = (torch.rand(2, 64, 64) > 0.8).float()
    out = m(x)
    target = m.counterfactual_utility_target(out, y)
    assert target.min() >= 0.0 and target.max() <= 1.0
    losses = cuge_loss(m, out, y, masks)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_cuge_no_gt_mask_input_contract():
    # forward signature accepts only x (+return_map): inference never sees GT masks/labels
    import inspect
    sig = inspect.signature(CUGEModel.forward)
    params = [p for p in sig.parameters if p != "self"]
    assert params == ["x", "return_map"]
