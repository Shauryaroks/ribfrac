"""Whole-scan Stage 1 evaluation with the official RibFrac metrics (detection only).

Usage: python -m src.evaluation.eval_stage1 experiments/stage1_unet [--split val] [--limit N]
Writes <exp>/eval_<split>/{predictions.csv, metrics.json}. Stage 1 has no fracture type, so
predictions carry label_code -1 ("Ignore") and are excluded from the classification matrix.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import yaml

from src.data.annotations import load_info
from src.data.preprocessing import to_original_grid
from src.evaluation.detection import evaluate_scans
from src.models.detector import build_unet, detect_scan
from src.training.train_stage1 import split_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--split", default="val"); ap.add_argument("--limit", type=int)
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--pids", nargs="*", help="subset of the split")
    ap.add_argument("--out_name")
    a = ap.parse_args()
    exp = Path(a.exp)
    cfg = yaml.safe_load(open(exp / "config.yaml")); dcfg = yaml.safe_load(open(exp / "dataset_config.yaml"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet(**cfg["model"]).to(dev)
    model.load_state_dict(torch.load(exp / a.ckpt, map_location=dev, weights_only=False)["model"])
    info, proc = load_info(dcfg["info_csv"]), Path(dcfg["processed_dir"])
    pids = [p for p in split_ids(dcfg, a.split) if not a.pids or p in a.pids][: a.limit]
    out = exp / (a.out_name or f"eval_{a.split}"); out.mkdir(exist_ok=True)
    all_rows, times = [], []

    def cases():  # generator: one scan in memory at a time
        for i, pid in enumerate(pids, 1):
            meta = json.loads((proc / f"{pid}.json").read_text())
            hu = np.load(proc / f"{pid}_img.npy")
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred, rows = detect_scan(model, hu, dcfg["hu_window"], cfg["infer"], dev, cfg["amp"])
            times.append(time.perf_counter() - t0)
            pred = to_original_grid(pred, meta["cached"], meta["original"])
            # NN resampling can drop tiny components; official eval needs contiguous ids 1..n, so renumber
            present = set(np.unique(pred).tolist())
            rows = [r for r in rows if r["label_id"] in present]
            lut = np.zeros(256, np.uint8)
            for new, r in enumerate(rows, 1):
                lut[r["label_id"]] = new
            pred = lut[pred]
            rows = [dict(r, label_id=new, label_code=-1) for new, r in enumerate(rows, 1)]
            gt = sitk.GetArrayFromImage(sitk.ReadImage(f"{dcfg['raw_dir']}/{pid}-label.nii.gz"))
            all_rows.extend(dict(r, public_id=pid) for r in rows)
            print(f"{i}/{len(pids)} {pid}: {len(rows)} candidates, {times[-1]:.1f}s", flush=True)
            yield pid, gt, info[pid], pred, rows

    r = evaluate_scans(cases())
    # attach official per-candidate match (max_iou, hit_label): lets Stage 2 re-score without re-matching masks
    hits = pd.concat([pm[["pred_label", "max_iou", "hit_label"]].assign(public_id=pid)
                      for pid, pm, _ in r["per_scan"] if len(pm)])
    preds = pd.DataFrame(all_rows).merge(hits.rename(columns={"pred_label": "label_id"}), on=["public_id", "label_id"])
    preds.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame([(pid, n) for pid, _, n in r["per_scan"]], columns=["public_id", "num_gt"]).to_csv(
        out / "num_gt.csv", index=False)
    m = {"split": a.split, "n_scans": len(pids), "ckpt": a.ckpt,
         "recall_at_fp": {str(k): float(v) for k, v in r["key_recall"].items()},
         "average_recall": float(r["average_recall"]), "max_recall": float(max(r["recall"])),
         "fp_per_scan_at_max_recall": float(max(r["fp"])),
         "froc": {"fp": [float(v) for v in r["fp"]], "recall": [float(v) for v in r["recall"]]},
         "sec_per_scan_mean": float(np.mean(times)), "device": str(dev)}
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "froc"}, indent=1))


if __name__ == "__main__":
    main()
