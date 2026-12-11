import torch

from datasets.corruptions import CORRUPTIONS, apply_corruption, corruption_grid


def test_all_corruptions_shapes_and_range():
    x = torch.rand(2, 3, 32, 32)
    for name in CORRUPTIONS:
        for sev in (0, 1, 2):
            y = apply_corruption(name, x, sev, seed=7)
            assert y.shape == x.shape, name
            assert y.min() >= 0.0 and y.max() <= 1.0, name
            y2 = apply_corruption(name, x, sev, seed=7)
            assert torch.equal(y, y2), f"{name} not deterministic"


def test_grid_size():
    assert len(corruption_grid()) == 30
