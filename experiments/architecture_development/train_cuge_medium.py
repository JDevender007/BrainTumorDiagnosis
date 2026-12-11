"""Medium protocol (Master R&D Phase 4, local): CUGE vs ablations vs concat.

Full cluster-train (3,499), val (750), pretrained DenseNet121, 8 epochs, seed42,
batch16, AdamW+cosine, corruption-augmented training (gaussian sigma0.5 in normalized
space, 50% of batches, all arms equally), best-val (accuracy) checkpoint selection,
final eval val + test_local clean/gaussian-noise. Single seed -> NOT publication-grade;
labelled MEDIUM protocol in outputs. Usage: --arm {cuge,noexchange,concat}
"""
import argparse, copy, json, pathlib, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from datasets.brisc import BriscPairedDataset
from experiments.run import samples_from_manifest
from losses.losses import MultiTaskLoss2D
from models.multitask import MultiTaskConfig, ReliabilityGatedMultiTaskNet
from models.research.cuge_model import CUGEConfig, CUGEModel, cuge_loss

OUT = ROOT / "outputs/architecture_development/medium_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS, BS, SEED = 8, 16, 42

def make_dl(split, bs, shuffle=False):
    samples = samples_from_manifest(ROOT / "data/splits/brisc_cluster_split.json", split)
    ds = BriscPairedDataset(samples, image_size=224, augment=False)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)

@torch.no_grad()
def evaluate(model, dl, device, corrupt=False):
    model.eval(); correct = n = 0; dices = []
    for batch in dl:
        x, y = batch[0].to(device), batch[1].long().to(device)
        m = batch[2].float().to(device) if len(batch) > 2 else None
        if corrupt: x = x + torch.randn_like(x) * 0.5
        out = model(x)
        correct += (out["logits"].argmax(1) == y).sum().item(); n += len(y)
        if m is not None and out.get("fg_prob") is not None:
            p = out["fg_prob"][:, 0].float() > 0.5; g = m > 0.5
            inter = (p & g).sum(dim=(1, 2)).float()
            dices.extend((2 * inter / (p.sum(dim=(1, 2)) + g.sum(dim=(1, 2)) + 1e-6)).cpu().tolist())
    return {"acc": correct / max(n, 1), "dice": float(np.mean(dices)) if dices else None, "n": n}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); args = ap.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(SEED); np.random.seed(SEED)
    train_dl = make_dl("train", BS, shuffle=True)
    val_dl = make_dl("val", 32); test_dl = make_dl("test_local", 32)
    if args.arm == "cuge":
        model = CUGEModel(CUGEConfig(pretrained=True)).to(device); loss_fn = None
    elif args.arm == "noexchange":
        model = CUGEModel(CUGEConfig(pretrained=True, use_exchange=False)).to(device); loss_fn = None
    elif args.arm == "concat":
        model = ReliabilityGatedMultiTaskNet(MultiTaskConfig(pretrained=True, fusion="concat")).to(device)
        loss_fn = MultiTaskLoss2D(seg_weight=0.5)
    else:
        raise ValueError(args.arm)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_dl))
    rng = np.random.default_rng(SEED); best_acc, best_state, hist = -1, None, []
    t0 = time.time(); model.train()
    for ep in range(EPOCHS):
        tot = 0.0
        for batch in train_dl:
            x, y = batch[0].to(device), batch[1].long().to(device)
            m = batch[2].float().to(device) if len(batch) > 2 else None
            if rng.random() < 0.5: x = x + torch.randn_like(x) * 0.5
            out = model(x)
            loss = cuge_loss(model, out, y, m)["total"] if loss_fn is None else loss_fn(out, y, m)["total"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss)
        v = evaluate(model, val_dl, device); model.train()
        hist.append({"epoch": ep + 1, "train_loss": tot / len(train_dl), **v})
        print(args.arm, hist[-1], flush=True)
        if v["acc"] > best_acc:
            best_acc = v["acc"]; best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    res = {"arm": args.arm, "seed": SEED, "epochs": EPOCHS, "history": hist, "best_val_acc": best_acc,
           "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0, 1),
           "val_clean": evaluate(model, val_dl, device), "val_gaussian": evaluate(model, val_dl, device, True),
           "testlocal_clean": evaluate(model, test_dl, device), "testlocal_gaussian": evaluate(model, test_dl, device, True),
           "protocol_label": "MEDIUM single-seed 8ep pretrained full-cluster-train; not publication-grade"}
    torch.save({"model_state_dict": best_state, "arm": args.arm, "seed": SEED}, OUT / f"{args.arm}_medium.pt")
    (OUT / f"{args.arm}_medium.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("DONE", args.arm, res["val_clean"], res["val_gaussian"], res["testlocal_clean"])

if __name__ == "__main__":
    main()
