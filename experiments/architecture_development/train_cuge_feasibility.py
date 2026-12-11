"""Feasibility-only comparison: CUGE vs existing concat multitask (subset, 3 epochs).

NOT a publication ablation: reduced data/epochs, random-init backbones, single seed.
Purpose: verify CUGE trains end-to-end on local GPU and corruption-augmented utility
supervision is computable/stable. Full protocol in reports/novel_architecture_report.md.
"""
import json, pathlib, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = pathlib.Path(r"D:\BrainTumorDiagnosis")
sys.path.insert(0, str(ROOT))
from datasets.brisc import BriscPairedDataset
from experiments.run import samples_from_manifest
from losses.losses import MultiTaskLoss2D
from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from models.research.cuge_model import CUGEConfig, CUGEModel, cuge_loss

OUT = ROOT / "outputs/architecture_development/feasibility_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)
SEED, EPOCHS, BS = 42, 3, 16
torch.manual_seed(SEED); np.random.seed(SEED)

def evenly(samples, n):
    idx = np.linspace(0, len(samples) - 1, min(n, len(samples))).astype(int)
    return Subset(ROOT / "data/splits/brisc_cluster_split.json" and samples, idx.tolist()) if False else [samples[i] for i in idx]

def make_ds(split, n):
    samples = samples_from_manifest(ROOT / "data/splits/brisc_cluster_split.json", split)
    return BriscPairedDataset(evenly(samples, n), image_size=224, augment=False)

train_ds = make_ds("train", 1200)
val_ds = make_ds("val", 300)
test_ds = make_ds("test_local", 400)
train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

def corrupt(x, rng):
    # gaussian noise in normalized tensor space on ~half the batch (feasibility approx)
    if rng.random() < 0.5:
        x = x + torch.randn_like(x) * 0.5
    return x

@torch.no_grad()
def evaluate(model, dl, loss_kind, corrupt_eval=False):
    model.eval()
    correct = n = 0; dices = []
    rng = np.random.default_rng(0)
    for batch in dl:
        x, y = batch[0].to(device), batch[1].long().to(device)
        m = batch[2].to(device) if len(batch) > 2 else None
        if corrupt_eval:
            x = x + torch.randn_like(x) * 0.5
        out = model(x)
        correct += (out["logits"].argmax(1) == y).sum().item(); n += len(y)
        if m is not None and out.get("fg_prob") is not None:
            p = (out["fg_prob"][:, 0].float() > 0.5); g = m.float() > 0.5
            inter = (p & g).sum(dim=(1, 2)).float()
            dices.extend((2 * inter / (p.sum(dim=(1, 2)) + g.sum(dim=(1, 2)) + 1e-6)).cpu().tolist())
    model.train()
    return {"acc": correct / max(n, 1), "dice": float(np.mean(dices)) if dices else None, "n": n}

def run(kind):
    torch.manual_seed(SEED)
    if kind == "cuge":
        model = CUGEModel(CUGEConfig(pretrained=False)).to(device)
        loss_fn = None
    else:
        model = ReliabilityGatedMultiTaskNet(MultiTaskConfig(pretrained=False, fusion="concat")).to(device)
        loss_fn = MultiTaskLoss2D(seg_weight=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_dl))
    rng = np.random.default_rng(SEED)
    t0 = time.time(); hist = []
    model.train()
    for ep in range(EPOCHS):
        tot = 0.0
        for batch in train_dl:
            x, y = batch[0].to(device), batch[1].long().to(device)
            m = batch[2].float().to(device) if len(batch) > 2 else None
            x = corrupt(x, rng)
            out = model(x)
            if kind == "cuge":
                loss = cuge_loss(model, out, y, m)["total"]
            else:
                loss = loss_fn(out, y, m)["total"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss)
        v = evaluate(model, val_dl, kind)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(train_dl), **v})
        print(kind, hist[-1], flush=True)
    res = {"kind": kind, "history": hist, "seconds": round(time.time() - t0, 1),
           "params": sum(p.numel() for p in model.parameters()),
           "val_clean": evaluate(model, val_dl, kind),
           "val_gaussian": evaluate(model, val_dl, kind, corrupt_eval=True),
           "testlocal_clean_FEASIBILITY_ONLY": evaluate(model, test_dl, kind),
           "testlocal_gaussian_FEASIBILITY_ONLY": evaluate(model, test_dl, kind, corrupt_eval=True)}
    torch.save({"model_state_dict": model.state_dict(), "kind": kind, "seed": SEED},
               OUT / f"{kind}_feasibility.pt")
    return res

results = {"cuge": run("cuge"), "concat": run("concat"),
           "protocol": {"subset_train": 1200, "val": 300, "test_local": 400, "epochs": EPOCHS,
                        "batch": BS, "seed": SEED, "pretrained": False, "corruption_train": "gaussian sigma0.5 normalized-space p=0.5/batch",
                        "label": "FEASIBILITY ONLY - not publication ablation"}}
(OUT / "feasibility_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(json.dumps(results, indent=1, default=float)[:2000])
