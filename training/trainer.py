"""Training loops (2D multitask/classification and 3D BraTS).

Protocol: AdamW + cosine schedule, early stopping on validation, best/last
checkpoints with full RNG resume state, per-epoch history + progress.json.
Gradient accumulation is implemented correctly: zero_grad at the START of
each accumulation window; any remainder at epoch end is stepped.
AMP uses the actual device type (works for CUDA and ROCm-HIP, where
torch reports device type 'cuda'; CPU falls back to no AMP).
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from losses.losses import MultiTaskLoss2D, multiclass_dice_ce


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


@dataclass
class Train2DConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 7
    grad_clip: float = 1.0
    grad_accumulation: int = 1
    amp: bool = True
    seed: int = 42
    output_dir: str = "outputs/runs/run"
    no_tumor_index: int = 3


def _save_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_multitask_2d(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                       loss_fn: MultiTaskLoss2D, cfg: Train2DConfig,
                       device: torch.device, resume: bool = True) -> dict:
    set_seed(cfg.seed)
    model = model.to(device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)
    history: list[dict] = []
    best_f1, best_epoch, patience = -1.0, 0, 0
    start_epoch = 0
    run_start = time.time()
    last_path = out_dir / "last.pt"

    if resume and last_path.exists():
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            opt.load_state_dict(ck["optimizer_state_dict"])
            sched.load_state_dict(ck["scheduler_state_dict"])
            if ck.get("scaler_state_dict") and use_amp:
                scaler.load_state_dict(ck["scaler_state_dict"])
            history = list(ck["history"])
            best_f1, best_epoch, patience = float(ck["best_f1"]), int(ck["best_epoch"]), int(ck["patience"])
            start_epoch = int(ck["epoch"])
            rng = ck.get("rng_state", {})
            if "torch" in rng: torch.set_rng_state(rng["torch"].cpu())
            if "numpy" in rng: np.random.set_state(rng["numpy"])
            if "python" in rng: random.setstate(rng["python"])
            print(f"RESUME from epoch {start_epoch} (best val macro-F1 {best_f1:.4f} @ {best_epoch})", flush=True)
        except Exception as e:
            print(f"Resume failed ({e}); starting fresh", flush=True)
            history, start_epoch = [], 0

    def write_progress(status: str, epoch_time: float):
        elapsed = time.time() - run_start
        done = len(history)
        eta = (elapsed / max(done, 1)) * (cfg.epochs - done) if done else 0.0
        payload = {"status": status, "epoch": done, "epochs_total": cfg.epochs,
                   "epoch_time_s": round(epoch_time, 1), "elapsed_s": round(elapsed, 1), "eta_s": round(eta, 1),
                   "best_val_macro_f1": best_f1, "best_epoch": best_epoch}
        if history:
            payload["val_f1"] = history[-1].get("val_macro_f1")
        tmp = out_dir / "progress.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(out_dir / "progress.json")

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        sums = {"total": 0.0, "cls": 0.0, "seg": 0.0, "cons": 0.0, "rel": 0.0}
        nb = 0
        for bi, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg.epochs}", leave=False)):
            images, labels = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            masks = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
            with autocast("cuda", enabled=use_amp):
                outputs = model(images)
                losses = loss_fn(outputs, labels, masks)
                loss = losses["total"] / cfg.grad_accumulation
            scaler.scale(loss).backward()
            window_end = ((bi + 1) % cfg.grad_accumulation == 0) or (bi == len(train_loader) - 1)
            if window_end:
                scaler.unscale_(opt)
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            for k in sums:
                key = "total" if k == "total" else f"l_{k}"
                sums[k] += float(losses[key].detach()) if key in losses else 0.0
            nb += 1
        sched.step()
        # validation
        model.eval()
        yp, yt = [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch[0].to(device, non_blocking=True)
                yp.append(model(images)["logits"].argmax(1).cpu().numpy())
                yt.append(batch[1].numpy())
        yp = np.concatenate(yp); yt = np.concatenate(yt)
        val_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        val_acc = float((yp == yt).mean())
        info = {"epoch": epoch + 1, "epoch_time_s": round(time.time() - t0, 1),
                **{f"train_{k}": round(v / max(nb, 1), 6) for k, v in sums.items()},
                "val_macro_f1": val_f1, "val_accuracy": val_acc,
                "lr": opt.param_groups[0]["lr"]}
        history.append(info)
        print(f"epoch {epoch+1} loss={info['train_total']:.4f} cls={info['train_cls']:.4f} "
              f"seg={info['train_seg']:.4f} cons={info['train_cons']:.4f} valF1={val_f1:.4f} valAcc={val_acc:.4f}", flush=True)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch + 1, 0
            _save_checkpoint(out_dir / "best.pt", {"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                                                    "val_macro_f1": val_f1, "config": {"seed": cfg.seed}})
        else:
            patience += 1
        _save_checkpoint(last_path, {
            "epoch": epoch + 1, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "history": history, "best_f1": best_f1, "best_epoch": best_epoch, "patience": patience,
            "rng_state": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
        })
        write_progress("running", time.time() - t0)
        if patience >= cfg.patience:
            print(f"early stopping at epoch {epoch+1}", flush=True)
            break
    write_progress("completed", 0.0)
    return {"best_val_macro_f1": best_f1, "best_epoch": best_epoch, "history": history,
            "best_checkpoint": str(out_dir / "best.pt")}


@dataclass
class Train3DConfig:
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-5
    patience: int = 12
    grad_clip: float = 1.0
    grad_accumulation: int = 2
    amp: bool = True
    seed: int = 42
    output_dir: str = "outputs/runs/brats"


def train_brats_3d(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                   cfg: Train3DConfig, device: torch.device) -> dict:
    """BraTS training (patch-level). Val metric = mean region Dice on val patches (approx;
    full-volume sliding-window region Dice is computed at evaluation time)."""
    set_seed(cfg.seed)
    model = model.to(device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)
    history, best, best_ep, patience = [], -1.0, 0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, nb = 0.0, 0
        for bi, (vol, seg) in enumerate(tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg.epochs}", leave=False)):
            vol, seg = vol.to(device, non_blocking=True), seg.to(device, non_blocking=True)
            with autocast("cuda", enabled=use_amp):
                logits = model(vol)
                loss = multiclass_dice_ce(logits, seg) / cfg.grad_accumulation
            scaler.scale(loss).backward()
            if ((bi + 1) % cfg.grad_accumulation == 0) or (bi == len(train_loader) - 1):
                scaler.unscale_(opt)
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()) * cfg.grad_accumulation; nb += 1
        sched.step()
        model.eval()
        dices = []
        with torch.no_grad():
            for vol, seg in val_loader:
                vol = vol.to(device)
                with autocast("cuda", enabled=use_amp):
                    pred = model(vol).argmax(1).cpu().numpy()
                gt = seg.numpy()
                for i in range(len(gt)):
                    for lab in (1, 2, 3, 4):
                        p, g = pred[i] == lab, gt[i] == lab
                        dices.append(1.0 if (p.sum() == 0 and g.sum() == 0) else 2 * np.logical_and(p, g).sum() / max(p.sum() + g.sum(), 1))
        val_dice = float(np.mean(dices)) if dices else 0.0
        info = {"epoch": epoch + 1, "epoch_time_s": round(time.time() - t0, 1),
                "train_loss": round(tot / max(nb, 1), 6), "val_patch_dice": val_dice, "lr": opt.param_groups[0]["lr"]}
        history.append(info)
        print(f"epoch {epoch+1} loss={info['train_loss']:.4f} valPatchDice={val_dice:.4f}", flush=True)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_dice > best:
            best, best_ep, patience = val_dice, epoch + 1, 0
            _save_checkpoint(out_dir / "best.pt", {"epoch": epoch + 1, "model_state_dict": model.state_dict(), "val_patch_dice": val_dice})
        else:
            patience += 1
        _save_checkpoint(out_dir / "last.pt", {"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                                                "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(),
                                                "history": history, "best": best, "best_epoch": best_ep, "patience": patience})
        if patience >= cfg.patience:
            print("early stopping", flush=True)
            break
    return {"best_val_patch_dice": best, "best_epoch": best_ep, "history": history, "best_checkpoint": str(out_dir / "best.pt")}
