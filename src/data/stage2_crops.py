"""Extract tri-planar 2.5D crops (axial, coronal, sagittal through the centre) for Stage 2.

Samples per split = Stage 1 candidates (from <stage1_exp>/eval_<split>/predictions.csv), labelled by the
official match: max_iou > 0.2 -> fracture (type = GT code of hit_label), max_iou == 0 -> not fracture,
0 < max_iou <= 0.2 -> ambiguous (fracture = -1, ignored by the fracture loss, still evaluated).
Train split additionally gets every GT instance (centroid of the cached mask) as an extra positive.
Usage: python -m src.data.stage2_crops configs/stage2_crops.yaml
Output: <out_dir>/<split>.npy (int16 HU, [N, 3, P, P]) and <split>.csv (one row per crop).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

from src.data.annotations import load_info

HIT_IOU = 0.2  # official detection hit threshold


def triplanar(vol: np.ndarray, c_zyx: np.ndarray, px: int) -> np.ndarray:
    """[3, px, px] int16: axial (y,x), coronal (z,x), sagittal (z,y) planes centred on c; padded with -1024."""
    h = px // 2
    pad = np.pad(vol[max(c_zyx[0] - h, 0): c_zyx[0] + h, max(c_zyx[1] - h, 0): c_zyx[1] + h,
                     max(c_zyx[2] - h, 0): c_zyx[2] + h],
                 [(max(h - c, 0), max(c + h - n, 0)) for c, n in zip(c_zyx, vol.shape)], constant_values=-1024)
    return np.stack([pad[h], pad[:, h], pad[:, :, h]]).astype(np.int16)


def label_candidates(preds: pd.DataFrame, info: dict[str, dict[int, int]]) -> pd.DataFrame:
    p = preds.copy()
    p["fracture"] = np.where(p.max_iou > HIT_IOU, 1, np.where(p.max_iou > 0, -1, 0))
    codes = [info[pid].get(int(h), 0) if f == 1 else 0 for pid, h, f in zip(p.public_id, p.hit_label, p.fracture)]
    p["type"] = [c - 1 if c > 0 else -1 for c in codes]  # 0..3 for codes 1..4, -1 = no / unknown type
    p["source"] = "stage1"
    return p


def gt_samples(proc: Path, pid: str, codes: dict[int, int]) -> pd.DataFrame:
    lbl = np.load(proc / f"{pid}_lbl.npy", mmap_mode="r")[:]
    ids = sorted(codes)
    cents = ndimage.center_of_mass(lbl > 0, lbl, ids)
    return pd.DataFrame({"public_id": pid, "label_id": ids, "cz": [c[0] for c in cents], "cy": [c[1] for c in cents],
                         "cx": [c[2] for c in cents], "fracture": 1, "type": [codes[i] - 1 if codes[i] > 0 else -1 for i in ids],
                         "source": "gt", "confidence": np.nan, "max_iou": np.nan, "hit_label": ids})


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    dcfg = yaml.safe_load(open(cfg["dataset_config"]))
    proc, out = Path(dcfg["processed_dir"]), Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    info = load_info(dcfg["info_csv"])
    for split in ("train", "val", "test"):
        preds = pd.read_csv(Path(cfg["stage1_exp"]) / f"eval_{split}" / "predictions.csv")
        df = label_candidates(preds, info)
        if split == "train":
            df = pd.concat([df] + [gt_samples(proc, p, info[p]) for p in df.public_id.unique()], ignore_index=True)
        crops = np.empty((len(df), 3, cfg["extract_px"], cfg["extract_px"]), np.int16)
        for pid, idx in df.groupby("public_id").groups.items():
            vol = np.load(proc / f"{pid}_img.npy", mmap_mode="r")
            for i in idx:
                c = np.rint(df.loc[i, ["cz", "cy", "cx"]].to_numpy(float)).astype(int)
                crops[i] = triplanar(vol, c, cfg["extract_px"])
        np.save(out / f"{split}.npy", crops)
        df.to_csv(out / f"{split}.csv", index=False)
        print(split, len(df), df.groupby(["source", "fracture"]).size().to_dict(),
              "types:", df[df.fracture == 1].type.value_counts().sort_index().to_dict(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/stage2_crops.yaml")
