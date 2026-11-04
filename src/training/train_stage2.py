"""Train / evaluate a Stage 2 candidate classifier. Resumes automatically from <out_dir>/last.pt.

Train:    python -m src.training.train_stage2 configs/stage2_resnet18.yaml
Evaluate: python -m src.training.train_stage2 configs/stage2_resnet18.yaml --eval val   (or test)
Model selection = official FROC average recall on the val candidates (rescored, see evaluation.detection.rescore).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from src.data.annotations import load_info
from src.evaluation.detection import rescore
from src.models.classifier import build_classifier
from src.training.train_stage1 import seed_all, split_ids

TYPES = ["displaced", "nondisplaced", "buckle", "segmental"]


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path))
    if "base" in cfg:  # one level of inheritance: experiment file overrides base keys
        cfg = {**load_config(str(Path(path).parent / cfg.pop("base"))), **cfg}
    return cfg


class CropDataset(Dataset):
    def __init__(self, crops: np.ndarray, df: pd.DataFrame, crop_px: int, hu_window: list[float], train: bool):
        self.crops, self.df, self.px, self.win, self.train = crops, df.reset_index(drop=True), crop_px, hu_window, train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        x = self.crops[i].astype(np.float32)
        lo, hi = self.win
        x = (np.clip(x, lo, hi) - lo) / (hi - lo)
        m = x.shape[-1] - self.px
        oy, ox = (np.random.randint(0, m + 1, 2) if self.train else (m // 2, m // 2))
        x = x[:, oy:oy + self.px, ox:ox + self.px]
        if self.train and np.random.rand() < 0.5:  # left-right: flips x in axial (y,x) and coronal (z,x) planes
            x = np.concatenate([x[:2, :, ::-1], x[2:]])
        r = self.df.loc[i]
        return torch.from_numpy(x.copy()), torch.tensor(float(r.fracture)), torch.tensor(int(r.type))


def predict(model, loader, dev, amp, prep) -> np.ndarray:
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
        for x, _, _ in loader:
            out.append(model(prep(x.to(dev))).float().cpu())
    return torch.cat(out).numpy()


def to_preds(df: pd.DataFrame, logits: np.ndarray, cls_thresh: float) -> pd.DataFrame:
    prob = 1 / (1 + np.exp(-logits[:, 0]))
    typ = logits[:, 1:].argmax(1) + 1
    return df.assign(prob=prob, label_code=np.where(prob >= cls_thresh, typ, -1),
                     **{f"p_{t}": v for t, v in zip(TYPES, torch.softmax(torch.from_numpy(logits[:, 1:]), 1).numpy().T)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--eval"); ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.epochs:
        cfg["epochs"] = a.epochs
    dcfg = yaml.safe_load(open(cfg["dataset_config"]))
    out, crops_dir = Path(cfg["out_dir"]), Path(cfg["crops_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and dev.type == "cuda"
    info = load_info(dcfg["info_csv"])

    model = build_classifier(cfg["model"], cfg.get("pretrained", True) and not a.eval, cfg["img_size"],
                             init_from=cfg.get("init_from"), **cfg.get("model_kwargs", {})).to(dev)
    mean = torch.tensor(model.pretrained_cfg.get("mean", (0.5,) * 3), device=dev).view(1, 3, 1, 1)
    std = torch.tensor(model.pretrained_cfg.get("std", (0.5,) * 3), device=dev).view(1, 3, 1, 1)

    def prep(x):  # resize on GPU (crop_px -> img_size), then pretrained normalisation
        return (F.interpolate(x, size=cfg["img_size"], mode="bilinear", align_corners=False) - mean) / std

    def loader(split, train):
        df = pd.read_csv(crops_dir / f"{split}.csv"); crops = np.load(crops_dir / f"{split}.npy")
        keep = (df.fracture >= 0).to_numpy() if train else np.ones(len(df), bool)
        ds = CropDataset(crops[keep], df[keep], cfg["crop_px"], dcfg["hu_window"], train)
        if not train:
            return df, DataLoader(ds, cfg["batch_size"] * 2, num_workers=cfg["workers"])
        pos = ds.df.fracture.to_numpy() == 1
        w = np.where(pos, 0.5 / pos.sum(), 0.5 / (~pos).sum())  # 50/50 fracture vs not per batch on average
        sampler = WeightedRandomSampler(w, cfg["samples_per_epoch"], generator=torch.Generator().manual_seed(cfg["seed"]))
        return ds.df, DataLoader(ds, cfg["batch_size"], sampler=sampler, num_workers=cfg["workers"],
                                 pin_memory=True, drop_last=True, persistent_workers=True)

    if a.eval:
        evaluate(model, out, a.eval, loader, dev, amp, prep, info, dcfg, cfg)
        return

    shutil.copy(a.config, out / "config_file.yaml")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    tdf, tl = loader("train", True)
    vdf, vl = loader("val", False)
    tc = np.bincount(tdf.type[tdf.type >= 0], minlength=4)
    type_w = torch.tensor(tc.sum() / (4 * tc), dtype=torch.float32, device=dev)  # inverse frequency
    print(f"train crops {len(tdf)} (fracture {int((tdf.fracture == 1).sum())}), type counts {tc.tolist()}, "
          f"val candidates {len(vdf)}; params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(tl),
                                                pct_start=cfg.get("warmup_frac", 0.05))
    scaler = torch.amp.GradScaler(enabled=amp)
    start, best, stale = 0, -1.0, 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        start, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        print(f"resumed at epoch {start}, best {best:.4f}")
    tb = SummaryWriter(out / "tb")
    val_pids = split_ids(dcfg, "val")
    dist, teacher = cfg.get("distill"), None
    if dist:  # frozen fine-tuned teacher sees the same augmented batch as the student
        tcfg = load_config(dist["teacher_config"])
        teacher = build_classifier(tcfg["model"], False, tcfg["img_size"], **tcfg.get("model_kwargs", {})).to(dev)
        teacher.load_state_dict(torch.load(Path(tcfg["out_dir"]) / "best.pt", map_location=dev, weights_only=False)["model"])
        teacher.eval().requires_grad_(False)
        print(f"distilling from {tcfg['out_dir']} (alpha={dist['alpha']}, T={dist['T']})")

    for ep in range(start, cfg["epochs"]):
        t0 = time.time(); model.train(); tot = 0.0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for x, yf, yt in tl:
            x, yf, yt = prep(x.to(dev, non_blocking=True)), yf.to(dev), yt.to(dev)
            with torch.autocast(dev.type, enabled=amp):
                lg = model(x).float()
            loss = F.binary_cross_entropy_with_logits(lg[:, 0], yf)
            if (yt >= 0).any():
                loss = loss + cfg["type_loss_weight"] * F.cross_entropy(lg[yt >= 0, 1:], yt[yt >= 0], weight=type_w)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                    tlg = teacher(x).float()
                T, al = dist["T"], dist["alpha"]
                # soft fracture target + type KL (types only meaningful on fracture samples); T^2 keeps grad scale
                kd = F.binary_cross_entropy_with_logits(lg[:, 0] / T, torch.sigmoid(tlg[:, 0] / T)) * T * T
                pos = yf == 1
                if pos.any():
                    kd = kd + F.kl_div(F.log_softmax(lg[pos, 1:] / T, 1), F.softmax(tlg[pos, 1:] / T, 1),
                                       reduction="batchmean") * T * T
                loss = (1 - al) * loss + al * kd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        r = rescore(to_preds(vdf, predict(model, vl, dev, amp, prep), cfg["cls_thresh"]), info, val_pids)
        stats = {"loss/train": tot / len(tl), "val/froc_avg_recall": r["average_recall"],
                 **{f"val/recall@{k}fp": v for k, v in r["key_recall"].items()},
                 "val/macro_F1": r["macro_F1"], "val/prediction_aware_F1": r["prediction_aware_F1"],
                 "lr": opt.param_groups[0]["lr"],
                 "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}
        for k, v in stats.items():
            tb.add_scalar(k, v, ep)
        score = r["average_recall"]
        improved = score > best
        best, stale = (score, 0) if improved else (best, stale + 1)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": ep, "best": best, "stale": stale, "config": cfg}
        torch.save(ck, out / "last.pt")
        if improved:
            torch.save(ck, out / "best.pt")
        with open(out / "log.csv", "a") as f:
            if f.tell() == 0:
                f.write("epoch," + ",".join(stats) + ",sec\n")
            f.write(f"{ep}," + ",".join(f"{float(v):.5f}" for v in stats.values()) + f",{time.time() - t0:.0f}\n")
        print(f"ep {ep} " + " ".join(f"{k}={float(v):.4f}" for k, v in stats.items()) + f" {time.time() - t0:.0f}s"
              + (" *" if improved else ""), flush=True)
        if stale >= cfg["early_stop_patience"]:
            print("early stop"); break


def evaluate(model, out, split, loader, dev, amp, prep, info, dcfg, cfg) -> None:
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    df, dl = loader(split, False)
    preds = to_preds(df, predict(model, dl, dev, amp, prep), cfg["cls_thresh"])
    r = rescore(preds, info, split_ids(dcfg, split))
    ev = out / f"eval_{split}"; ev.mkdir(exist_ok=True)
    preds.to_csv(ev / "predictions.csv", index=False)
    # Instance-level type classification on detected fractures with a known type (decoupled from detection)
    hit = preds[(preds.fracture == 1) & (preds.type >= 0)]
    y, p = hit.type.to_numpy(), hit[[f"p_{t}" for t in TYPES]].to_numpy()
    clf = {"n": int(len(hit)), "accuracy": float((p.argmax(1) == y).mean()) if len(hit) else None,
           "report": classification_report(y, p.argmax(1), labels=range(4), target_names=TYPES, output_dict=True,
                                           zero_division=0),
           "confusion_matrix(rows=true)": confusion_matrix(y, p.argmax(1), labels=range(4)).tolist()}
    try:
        clf["auroc_macro_ovr"] = float(roc_auc_score(y, p, multi_class="ovr", labels=range(4)))
    except ValueError as e:
        clf["auroc_macro_ovr"] = f"n/a: {e}"
    m = {"split": split, "froc_avg_recall": r["average_recall"], "recall_at_fp": {str(k): v for k, v in r["key_recall"].items()},
         "max_recall": max(r["recall"]), "official_macro_F1": r["macro_F1"], "official_target_aware_F1": r["target_aware_F1"],
         "official_prediction_aware_F1": r["prediction_aware_F1"],
         "official_confusion_matrix": r["confusion_matrix"].to_dict(), "type_classification_on_hits": clf,
         "froc": {"fp": r["fp"], "recall": r["recall"]}}
    (ev / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    print(json.dumps({k: v for k, v in m.items() if k not in ("froc", "official_confusion_matrix")}, indent=1, default=float))
    print(r["confusion_matrix"])


if __name__ == "__main__":
    main()
