import torch

from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from models.research.proposed_model import SelectiveMultitaskModel


def test_forward_shapes():
    m = SelectiveMultitaskModel(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="reliability", seg_decoder="lightweight"))
    m.eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224))
    assert out["logits"].shape == (2, 4)
    assert out["seg_logits"].shape == (2, 1, 224, 224)
    assert out["gate"].shape == (2, 1)


def test_signals_shapes():
    m = SelectiveMultitaskModel(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="lightweight"))
    m.eval()
    with torch.no_grad():
        sig = m.signals(torch.randn(2, 3, 224, 224))
    for k in ("cls_entropy", "seg_entropy", "fg_mass", "disagreement", "maxprob"):
        assert sig[k].shape == (2,), k
    assert torch.all((sig["disagreement"] >= 0) & (sig["disagreement"] <= 1))
