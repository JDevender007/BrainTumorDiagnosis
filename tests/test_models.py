import torch

from models.baselines import BackboneClassifier
from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet, seg_presence
from models.unet3d import UNet3D


def _multitask(fusion="reliability", backbone="densenet121", **kw):
    return ReliabilityGatedMultiTaskNet(MultiTaskConfig(
        backbone=backbone, pretrained=False, fusion=fusion, seg_decoder="lightweight", **kw))


def test_multitask_shapes_all_fusions():
    x = torch.randn(2, 3, 224, 224)
    for fusion in ("reliability", "concat", "attention"):
        m = _multitask(fusion=fusion)
        out = m(x)
        assert out["logits"].shape == (2, 4), fusion
        assert out["seg_logits"].shape == (2, 1, 224, 224), fusion
        assert out["fg_prob"].min() >= 0 and out["fg_prob"].max() <= 1
        if fusion == "reliability":
            assert out["gate"] is not None and out["gate"].shape == (2, 1)
            assert torch.all((out["gate"] >= 0) & (out["gate"] <= 1))
            assert out["signals"].shape == (2, 5)


def test_multitask_unet_decoder_shapes():
    m = ReliabilityGatedMultiTaskNet(MultiTaskConfig(
        backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="unet"))
    m.eval()
    out = m(torch.randn(1, 3, 224, 224))
    assert out["seg_logits"].shape == (1, 1, 224, 224)


def test_backbone_classifier_contract():
    m = BackboneClassifier("resnet50", pretrained=False)
    m.eval()  # BatchNorm1d head requires batch>1 in train mode
    out = m(torch.randn(1, 3, 224, 224))
    assert out["logits"].shape == (1, 4)


def test_seg_presence_empty_and_full():
    empty = torch.zeros(1, 1, 224, 224)
    full = torch.ones(1, 1, 224, 224) * 0.9
    assert seg_presence(empty).item() < 1e-3
    assert seg_presence(full).item() > 0.99


def test_unet3d_shapes():
    m = UNet3D(4, 5, base_channels=8)
    out = m(torch.randn(1, 4, 32, 32, 32))
    assert out.shape == (1, 5, 32, 32, 32)


def test_mc_dropout_bn_eval():
    m = _multitask()
    m.train()
    res = m.predict_mc(torch.randn(2, 3, 224, 224), passes=3)
    assert res["mean_probabilities"].shape == (2, 4)
    assert m.training is True  # mode restored
    assert torch.all(res["mutual_information"] >= 0)
