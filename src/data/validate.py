"""Validate every scan and build the instance table.

Usage: python -m src.data.validate configs/dataset.yaml
Outputs (results_dir): instances.csv, scans.csv, problems.csv (split: src/data/split.py)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from src.data.annotations import geometry_mismatch, join_instances, load_info, mask_instances, read_pair


def check_scan(args: tuple[str, str, dict[int, int]]) -> tuple[dict, list[dict], list[str]]:
    raw_dir, pid, codes = args
    try:
        img, lbl = read_pair(raw_dir, pid)  # full read: also catches truncated/corrupt files
    except Exception as e:  # log, never skip silently
        return {"public_id": pid, "ok": False}, [], [f"read error: {e}"]
    problems = geometry_mismatch(img, lbl)
    arr = sitk.GetArrayViewFromImage(img)
    rows, p2 = join_instances(pid, mask_instances(sitk.GetArrayFromImage(lbl)), codes)
    problems += p2
    scan = {"public_id": pid, "ok": not problems, "size_xyz": img.GetSize(),
            "spacing_xyz": tuple(round(s, 4) for s in img.GetSpacing()),
            "direction": tuple(round(d) for d in img.GetDirection()),
            "hu_min": int(arr.min()), "hu_max": int(arr.max()), "n_instances": len(rows)}
    return scan, rows, problems


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["results_dir"]); out.mkdir(parents=True, exist_ok=True)
    info = load_info(cfg["info_csv"])
    on_disk = {p.name.removesuffix("-image.nii.gz") for p in Path(cfg["raw_dir"]).glob("*-image.nii.gz")}
    problems = [{"public_id": p, "problem": "image file missing"} for p in sorted(set(info) - on_disk)]
    problems += [{"public_id": p, "problem": "not in info csv"} for p in sorted(on_disk - set(info))]
    jobs = [(cfg["raw_dir"], p, info[p]) for p in sorted(on_disk & set(info))]
    scans, insts = [], []
    with ProcessPoolExecutor(4) as ex:  # ponytail: 4 workers keeps RAM < ~6 GB on a 15 GB box
        for i, (scan, rows, probs) in enumerate(ex.map(check_scan, jobs), 1):
            scans.append(scan); insts += rows
            problems += [{"public_id": scan["public_id"], "problem": m} for m in probs]
            print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print()
    scans, insts, problems = pd.DataFrame(scans), pd.DataFrame(insts), pd.DataFrame(problems, columns=["public_id", "problem"])
    for name, df in [("scans", scans), ("instances", insts), ("problems", problems)]:
        df.to_csv(out / f"{name}.csv", index=False)

    print(f"scans: {len(scans)}  ok: {scans.ok.sum()}  problems: {len(problems)}")
    print(problems.to_string(index=False) if len(problems) else "no problems")
    print("spacing xyz (min/max):", np.array(scans.spacing_xyz.tolist()).min(0), np.array(scans.spacing_xyz.tolist()).max(0))
    print("slices (min/max):", min(s[2] for s in scans.size_xyz), max(s[2] for s in scans.size_xyz),
          " in-plane sizes:", sorted({s[:2] for s in scans.size_xyz}))
    print("directions:", scans.direction.value_counts().to_dict())
    print("HU range:", scans.hu_min.min(), scans.hu_max.max())
    print("instance voxels (p5/p50/p95):", np.percentile(insts.voxels, [5, 50, 95]).round())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/dataset.yaml")
