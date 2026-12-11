import torch

from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from training.trainer import set_seed


def test_seed_determinism_forward():
    set_seed(123)
    m1 = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="lightweight"))
    set_seed(123)
    m2 = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="lightweight"))
    x = torch.randn(1, 3, 224, 224)
    m1.eval(); m2.eval()
    with torch.no_grad():
        a = m1(x)["logits"]; b = m2(x)["logits"]
    assert torch.allclose(a, b, atol=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    set_seed(7)
    m = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="attention", seg_decoder="lightweight"))
    p = tmp_path / "ck.pt"
    torch.save({"model_state_dict": m.state_dict()}, p)
    m2 = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="attention", seg_decoder="lightweight"))
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m2.load_state_dict(ck["model_state_dict"])  # strict: must match exactly
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
