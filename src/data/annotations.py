"""RibFrac annotation parsing.

Masks are instance masks: voxel value k>0 = fracture instance k of that scan.
info CSV maps (public_id, label_id) -> label_code:
  0 = background row, 1 displaced, 2 non-displaced, 3 buckle, 4 segmental, -1 ignore/unknown type.
-1 instances are still fractures for detection; they are excluded from type classification.
Array convention: SimpleITK arrays are (z, y, x); all voxel coords here are zyx.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

CLASSIFIABLE = (1, 2, 3, 4)


def load_info(csv_path: str | Path) -> dict[str, dict[int, int]]:
    """public_id -> {label_id: label_code}, background rows (label_id 0) dropped."""
    df = pd.read_csv(csv_path)
    df = df[df.label_id != 0]
    out: dict[str, dict[int, int]] = {}
    for pid, lid, code in df[["public_id", "label_id", "label_code"]].itertuples(index=False):
        out.setdefault(pid, {})[int(lid)] = int(code)
    return out


def mask_instances(mask: np.ndarray) -> list[dict]:
    """Per-instance zyx bounding box (inclusive start, exclusive stop), centroid and voxel count."""
    insts = []
    for i, sl in enumerate(ndimage.find_objects(mask.astype(np.int32)), start=1):
        if sl is None:
            continue
        sub = mask[sl] == i
        cz, cy, cx = (c + s.start for c, s in zip(ndimage.center_of_mass(sub), sl))
        insts.append({
            "label_id": i,
            "bbox_zyx": tuple(v for s in sl for v in (s.start, s.stop)),  # z0,z1,y0,y1,x0,x1
            "centroid_zyx": (float(cz), float(cy), float(cx)),
            "voxels": int(sub.sum()),
        })
    return insts


def join_instances(public_id: str, insts: list[dict], codes: dict[int, int]) -> tuple[list[dict], list[str]]:
    """Attach label_code to each mask instance; return rows and a list of inconsistency messages."""
    problems = []
    mask_ids = {d["label_id"] for d in insts}
    if missing := sorted(set(codes) - mask_ids):
        problems.append(f"csv ids not in mask: {missing}")
    if extra := sorted(mask_ids - set(codes)):
        problems.append(f"mask ids not in csv: {extra}")
    rows = [{"public_id": public_id, **d, "label_code": codes.get(d["label_id"])} for d in insts]
    return rows, problems


def read_pair(raw_dir: str | Path, public_id: str) -> tuple[sitk.Image, sitk.Image]:
    raw_dir = Path(raw_dir)
    return (sitk.ReadImage(str(raw_dir / f"{public_id}-image.nii.gz")),
            sitk.ReadImage(str(raw_dir / f"{public_id}-label.nii.gz")))


def geometry_mismatch(img: sitk.Image, lbl: sitk.Image, tol: float = 1e-3) -> list[str]:
    """Image/label must share size, spacing, origin and direction to be voxel-aligned."""
    p = []
    if img.GetSize() != lbl.GetSize():
        p.append(f"size {img.GetSize()} vs {lbl.GetSize()}")
    for name in ("GetSpacing", "GetOrigin", "GetDirection"):
        a, b = np.array(getattr(img, name)()), np.array(getattr(lbl, name)())
        if not np.allclose(a, b, atol=tol):
            p.append(f"{name[3:].lower()} {a.round(3).tolist()} vs {b.round(3).tolist()}")
    return p
