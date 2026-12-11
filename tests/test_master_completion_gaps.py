"""Master-completion gap tests: ASSD, Generalized Dice, ViT baseline, Grad-CAM++/IG/occlusion, DeLong."""
import numpy as np
import torch
import torch.nn.functional as F

from metrics.metrics import assd, hd95
from losses.losses import generalized_dice_loss, multiclass_dice_ce


def test_assd_identical_and_shifted():
    a = np.zeros((20, 20), bool); a[5:15, 5:15] = True
    assert assd(a, a) == 0.0
    b = np.zeros((20, 20), bool); b[6:16, 5:15] = True
    v = assd(a, b)
    assert 0.4 < v < 1.5  # one-pixel shift: analytic ASSD = 0.5
    assert np.isnan(assd(a, np.zeros((20, 20), bool)))


def test_generalized_dice_perfect_and_empty_class():
    logits = torch.zeros(1, 3, 8, 8, 8)
    tgt = torch.ones(1, 8, 8, 8, dtype=torch.long)
    logits[0, 1] = 5.0
    assert generalized_dice_loss(logits, tgt).item() < 0.05
    loss = generalized_dice_loss(torch.randn(2, 4, 4, 4, 4), torch.randint(0, 4, (2, 4, 4, 4)))
    assert torch.isfinite(loss) and 0.0 <= loss.item() <= 1.0
    # no NaN when a class is absent from both pred-score mass and target
    l2 = generalized_dice_loss(torch.randn(1, 3, 4, 4, 4), torch.zeros(1, 4, 4, 4, dtype=torch.long))
    assert torch.isfinite(l2)


def test_vit_classifier_forward_contract_cpu():
    torch.manual_seed(0)
    from models.baselines import ViTClassifier
    m = ViTClassifier(num_classes=4, pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224))
    assert out["logits"].shape == (1, 4)
    assert out["seg_logits"] is None


def test_gradcampp_ig_occlusion_shapes_and_faithfulness_smoke():
    from evaluation.explainability import gradcam_plusplus, integrated_gradients, occlusion_sensitivity, mass_in_mask
    from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
    torch.manual_seed(0)
    m = ReliabilityGatedMultiTaskNet(MultiTaskConfig(backbone="densenet121", pretrained=False, fusion="concat", seg_decoder="unet"))
    x = torch.randn(1, 3, 64, 64)
    heat, cls = gradcam_plusplus(m, x)
    assert heat.shape == (64, 64) and 0.0 <= heat.min() and heat.max() <= 1.0 + 1e-6
    def score_fn(xi):
        return m(xi)["logits"]
    ig = integrated_gradients(score_fn, x, cls, steps=5)
    assert ig.shape == (3, 64, 64) and np.isfinite(ig).all()
    occ = occlusion_sensitivity(score_fn, x, cls, patch=16, stride=16)
    assert occ.shape == (64, 64) and np.isfinite(occ).all()
    assert 0.0 <= mass_in_mask(np.abs(occ), np.ones((64, 64), bool)) <= 1.0


def test_delong_known_cases():
    from evaluation.statistics import delong_test
    rng = np.random.default_rng(0)
    y = np.array([0] * 50 + [1] * 50)
    good = np.concatenate([rng.normal(0, 1, 50), rng.normal(2, 1, 50)])
    bad = rng.normal(0, 1, 100)
    r = delong_test(y, good, bad)
    assert r["auc_a"] > 0.85 and r["p"] < 0.05
    r_same = delong_test(y, good, good)
    assert r_same["auc_a"] == r_same["auc_b"] and (r_same["p"] == 1.0 or np.isnan(r_same["p"]) or r_same["p"] > 0.9)
