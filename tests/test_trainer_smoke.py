"""Tiny end-to-end training smoke (synthetic dataset, CPU-safe, few steps)."""
import torch
from torch.utils.data import DataLoader, Dataset

from losses.losses import MultiTaskLoss2D
from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from training.trainer import Train2DConfig, train_multitask_2d


class TinyDS(Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        x = torch.randn(3, 64, 64)
        y = torch.tensor(i % 4)
        m = torch.zeros(64, 64, dtype=torch.int64)
        if y.item() != 3:
            m[20:40, 20:40] = 1
        return x, y, m


def test_tiny_training_runs(tmp_path):
    # encoder expects 224-ish inputs for shape sanity but works at 64 too (seg interp to input hw)
    model = ReliabilityGatedMultiTaskNet(MultiTaskConfig(
        backbone="densenet121", pretrained=False, fusion="reliability", seg_decoder="lightweight"))
    loader = DataLoader(TinyDS(), batch_size=4, shuffle=True)
    lossfn = MultiTaskLoss2D(seg_weight=0.5, consistency_weight=0.1)
    cfg = Train2DConfig(epochs=1, batch_size=4, lr=1e-3, patience=1,
                        output_dir=str(tmp_path / "run"), amp=False, grad_accumulation=2)
    result = train_multitask_2d(model, loader, loader, lossfn, cfg, torch.device("cpu"))
    assert result["best_checkpoint"]
    import pathlib
    assert pathlib.Path(result["best_checkpoint"]).exists()
    assert len(result["history"]) == 1
