"""Resample CT + instance mask to a common spacing and cache as .npy (zyx) + geometry json.

HU is stored raw as int16; windowing/normalisation happens at load time (window is a config knob).
Predictions made on the cached grid go back to the original grid with `to_original_grid`,
because the official evaluation compares masks on the original voxel grid.
Usage: python -m src.data.preprocessing configs/dataset.yaml
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml

from src.data.annotations import read_pair


def resample(img: sitk.Image, spacing: tuple[float, float, float], is_label: bool) -> sitk.Image:
    """Resample to `spacing` (xyz mm), keeping origin/direction and physical extent."""
    size = [int(round(n * s / t)) for n, s, t in zip(img.GetSize(), img.GetSpacing(), spacing)]
    # ponytail: nearest for labels keeps instance ids; tiny instances can vanish, so callers check counts
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    src = img if is_label else sitk.Cast(img, sitk.sitkFloat32)
    return sitk.Resample(src, size, sitk.Transform(), interp, img.GetOrigin(), spacing,
                         img.GetDirection(), 0 if is_label else -1024, src.GetPixelID())


def geometry(img: sitk.Image) -> dict:
    return {"size": img.GetSize(), "spacing": img.GetSpacing(), "origin": img.GetOrigin(), "direction": img.GetDirection()}


def to_original_grid(arr_zyx: np.ndarray, cached: dict, original: dict) -> np.ndarray:
    """Nearest-neighbour map of a label array on the cached grid back onto the original grid."""
    im = sitk.GetImageFromArray(arr_zyx)
    im.SetSpacing(cached["spacing"]); im.SetOrigin(cached["origin"]); im.SetDirection(cached["direction"])
    out = sitk.Resample(im, original["size"], sitk.Transform(), sitk.sitkNearestNeighbor,
                        original["origin"], original["spacing"], original["direction"], 0, im.GetPixelID())
    return sitk.GetArrayFromImage(out)


def preprocess_scan(args: tuple[str, str, str, tuple]) -> tuple[str, list[int]]:
    raw_dir, out_dir, pid, spacing = args
    out = Path(out_dir)
    if (out / f"{pid}.json").exists():  # json written last => scan is complete
        return pid, []
    img, lbl = read_pair(raw_dir, pid)
    rimg, rlbl = resample(img, spacing, False), resample(lbl, spacing, True)
    a_img = np.clip(np.rint(sitk.GetArrayFromImage(rimg)), -1024, 3071).astype(np.int16)
    a_lbl = sitk.GetArrayFromImage(rlbl).astype(np.uint8)
    lost = sorted(set(np.unique(sitk.GetArrayViewFromImage(lbl))) - set(np.unique(a_lbl)))
    np.save(out / f"{pid}_img.npy", a_img); np.save(out / f"{pid}_lbl.npy", a_lbl)
    (out / f"{pid}.json").write_text(json.dumps(
        {"original": geometry(img), "cached": geometry(rimg), "lost_instances": [int(i) for i in lost]}))
    return pid, [int(i) for i in lost]


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["processed_dir"]); out.mkdir(parents=True, exist_ok=True)
    pids = sorted(p.name.removesuffix("-image.nii.gz") for p in Path(cfg["raw_dir"]).glob("*-image.nii.gz"))
    jobs = [(cfg["raw_dir"], str(out), p, tuple(cfg["target_spacing_xyz"])) for p in pids]
    lost_any = {}
    with ProcessPoolExecutor(cfg.get("workers", 4)) as ex:
        for i, (pid, lost) in enumerate(ex.map(preprocess_scan, jobs), 1):
            if lost:
                lost_any[pid] = lost
            print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print(f"\ndone. scans with instances lost by resampling: {lost_any or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/dataset.yaml")
