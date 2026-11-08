"""Scan-level bootstrap CIs for Stage 2 test metrics (paired: same resampled scans for every model)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.annotations import load_info
from src.evaluation.detection import rescore
from src.training.train_stage1 import split_ids

KEYS = ("average_recall", "macro_F1")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("exps", nargs="+")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--ref", default="E3_swin_tiny")
    p.add_argument("--out", default="results/stage2_test_bootstrap.json")
    a = p.parse_args()
    dcfg = yaml.safe_load(open("configs/dataset.yaml"))
    info, pids = load_info(dcfg["info_csv"]), split_ids(dcfg, a.split)
    preds = {Path(e).name: pd.read_csv(Path(e) / f"eval_{a.split}/predictions.csv") for e in a.exps}
    rng = np.random.default_rng(0)
    point = {k: {m: rescore(d, info, pids)[m] for m in KEYS} for k, d in preds.items()}
    boots = {k: {m: [] for m in KEYS} for k in preds}
    for _ in range(a.n):
        s = list(rng.choice(pids, len(pids), replace=True))
        for k, d in preds.items():
            r = rescore(d, info, s)
            for m in KEYS:
                boots[k][m].append(r[m])
    out = {}
    for k in preds:
        out[k] = {}
        for m in KEYS:
            b = np.array(boots[k][m]); diff = b - np.array(boots[a.ref][m])
            out[k][m] = {"point": float(point[k][m]), "ci95": np.percentile(b, [2.5, 97.5]).tolist(),
                         f"diff_vs_{a.ref}_ci95": np.percentile(diff, [2.5, 97.5]).tolist()}
    Path(a.out).write_text(json.dumps({"n_boot": a.n, "split": a.split, "n_scans": len(pids), "results": out}, indent=1))
    for k, v in out.items():
        print(k, {m: (round(x["point"], 3), [round(c, 3) for c in x["ci95"]],
                      [round(c, 3) for c in x[f"diff_vs_{a.ref}_ci95"]]) for m, x in v.items()})


if __name__ == "__main__":
    main()
