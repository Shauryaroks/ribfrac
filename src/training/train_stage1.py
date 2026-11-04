"""Train Stage 1 (3D U-Net). Resumes automatically from <out_dir>/last.pt.

Usage: python -m src.training.train_stage1 configs/stage1_unet.yaml [--epochs N] [--samples N]
Per-epoch model selection uses Dice on fixed val patches (cheap); FROC on whole val scans is
run separately by src.evaluation.eval_stage1 on best.pt (minutes per run).
"""
from __future__ import annotations

import argparse
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import PatchDataset
from src.models.detector import build_unet


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def split_ids(dcfg: dict, name: str) -> list[str]:
    s = pd.read_csv(Path(dcfg["results_dir"]) / "split.csv")
    return s.public_id[s.split == name].tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--epochs", type=int); ap.add_argument("--samples", type=int)
    ap.add_argument("--out_dir")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("epochs", "out_dir"):
        if getattr(a, k):
            cfg[k] = getattr(a, k)
    if a.samples:
        cfg["samples_per_epoch"] = cfg["val_patches"] = a.samples
    dcfg = yaml.safe_load(open(cfg["dataset_config"]))
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, out / "config.yaml"); shutil.copy(cfg["dataset_config"], out / "dataset_config.yaml")
    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and dev.type == "cuda"

    common = dict(proc_dir=dcfg["processed_dir"], patch=cfg["patch"], pos_fraction=cfg["pos_fraction"],
                  hu_window=dcfg["hu_window"], seed=cfg["seed"])
    tr = PatchDataset(split_ids(dcfg, "train"), n_samples=cfg["samples_per_epoch"], train=True, **common)
    va = PatchDataset(split_ids(dcfg, "val"), n_samples=cfg["val_patches"], train=False, **common)
    g = torch.Generator().manual_seed(cfg["seed"])
    tl = DataLoader(tr, cfg["batch_size"], shuffle=True, num_workers=cfg["workers"], pin_memory=True,
                    persistent_workers=True, generator=g)
    vl = DataLoader(va, cfg["batch_size"], num_workers=cfg["workers"], pin_memory=True)

    model = build_unet(**cfg["model"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = DiceCELoss(sigmoid=True)
    start, best, stale = 0, -1.0, 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        start, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        torch.set_rng_state(ck["rng"].cpu()); g.set_state(ck["gen"].cpu())
        print(f"resumed at epoch {start}, best val dice {best:.4f}")
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M  device: {dev}  amp: {amp}")
    tb = SummaryWriter(out / "tb")

    for ep in range(start, cfg["epochs"]):
        t0 = time.time(); model.train(); tl_sum = 0.0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            tl_sum += loss.item() * len(x)
        lr = opt.param_groups[0]["lr"]
        sched.step()

        model.eval(); vl_sum, inter, denom = 0.0, 0.0, 0.0
        with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                logit = model(x); vl_sum += loss_fn(logit, y).item() * len(x)
                p = (logit > 0).float(); inter += (p * y).sum().item(); denom += (p.sum() + y.sum()).item()
        dice = 2 * inter / max(denom, 1)
        stats = {"loss/train": tl_sum / len(tr), "loss/val": vl_sum / len(va), "dice/val": dice,
                 "lr": lr,
                 "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}
        for k, v in stats.items():
            tb.add_scalar(k, v, ep)
        improved = dice > best
        best, stale = (dice, 0) if improved else (best, stale + 1)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": ep, "best": best, "stale": stale,
              "rng": torch.get_rng_state(), "gen": g.get_state(), "config": cfg}
        torch.save(ck, out / "last.pt")
        if improved:
            torch.save(ck, out / "best.pt")
        with open(out / "log.csv", "a") as f:
            if f.tell() == 0:
                f.write("epoch," + ",".join(stats) + ",sec\n")
            f.write(f"{ep}," + ",".join(f"{v:.5f}" for v in stats.values()) + f",{time.time() - t0:.0f}\n")
        print(f"ep {ep} " + " ".join(f"{k}={v:.4f}" for k, v in stats.items()) + f" {time.time() - t0:.0f}s"
              + (" *" if improved else ""), flush=True)
        if stale >= cfg["early_stop_patience"]:
            print("early stop"); break


if __name__ == "__main__":
    main()
