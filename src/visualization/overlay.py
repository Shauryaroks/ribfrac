"""Visual image/mask alignment check: axial, coronal, sagittal slices through each instance centroid.

Usage: python -m src.visualization.overlay RibFrac1 RibFrac2 ...
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from src.data.annotations import read_pair


def plot_scan(pid: str, cfg: dict, out: Path) -> None:
    simg, slbl = read_pair(cfg["raw_dir"], pid)
    img, lbl = sitk.GetArrayFromImage(simg), sitk.GetArrayFromImage(slbl)
    sp = simg.GetSpacing()
    aspect = sp[2] / sp[0]  # stretch z so anatomy is not distorted
    win = np.clip((img + 200) / 1200, 0, 1)  # bone window [-200, 1000] HU
    inst = pd.read_csv(Path(cfg["results_dir"]) / "instances.csv").query("public_id == @pid")
    fig, axes = plt.subplots(len(inst), 3, figsize=(12, 4 * len(inst)), squeeze=False)
    for ax, (_, r) in zip(axes, inst.iterrows()):
        z, y, x = (int(round(float(v))) for v in r.centroid_zyx.strip("()").split(","))
        for a, (im, m, asp, t) in zip(ax, [(win[z], lbl[z], 1, f"axial z={z}"),
                                          (win[:, y], lbl[:, y], aspect, f"coronal y={y}"),
                                          (win[:, :, x], lbl[:, :, x], aspect, f"sagittal x={x}")]):
            a.imshow(im, cmap="gray", aspect=asp, origin="lower" if asp != 1 else "upper")
            a.contour(m == r.label_id, levels=[0.5], colors="r", linewidths=0.8,
                      origin="lower" if asp != 1 else "upper")
            a.set_title(f"{pid} id={r.label_id} code={r.label_code} {t}", fontsize=8); a.axis("off")
    fig.tight_layout(); fig.savefig(out / f"{pid}.png", dpi=80); plt.close(fig)


if __name__ == "__main__":
    cfg = yaml.safe_load(open("configs/dataset.yaml"))
    out = Path(cfg["results_dir"]) / "overlays"; out.mkdir(parents=True, exist_ok=True)
    for pid in sys.argv[1:]:
        plot_scan(pid, cfg, out); print(out / f"{pid}.png")
