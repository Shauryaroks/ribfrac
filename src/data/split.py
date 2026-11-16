"""Patient-level split, stratified by per-class fracture counts.

Tries `trials` random scan permutations and keeps the one whose per-split class proportions
are closest to the overall proportions (each scan stays in exactly one split).
Usage: python -m src.data.split configs/dataset.yaml
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODES = [-1, 1, 2, 3, 4]


def make_split(insts: pd.DataFrame, train: int, val: int, test: int, seed: int, trials: int = 2000) -> pd.DataFrame:
    counts = pd.crosstab(insts.public_id, insts.label_code).reindex(columns=CODES, fill_value=0)
    assert train + val + test == len(counts), "split sizes must cover all scans"
    ids, c = counts.index.to_numpy(), counts.to_numpy(float)
    names = np.array(["train"] * train + ["val"] * val + ["test"] * test)
    target = c.sum(0) / c.sum()
    rng, best, best_cost = np.random.default_rng(seed), None, np.inf
    for _ in range(trials):
        perm = rng.permutation(len(ids))
        cost = 0.0
        for n in ("val", "test"):  # train is the large remainder, so balancing val/test suffices
            s = c[perm[names == n]].sum(0)
            cost += np.abs(s / s.sum() - target).sum()
        if cost < best_cost:
            best, best_cost = perm, cost
    return pd.DataFrame({"public_id": ids[best], "split": names}).sort_values("public_id", key=lambda s: s.str[7:].astype(int))


if __name__ == "__main__":
    cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/dataset.yaml"))
    out = Path(cfg["results_dir"])
    insts = pd.read_csv(out / "instances.csv")
    split = make_split(insts, **cfg["split"])
    split.to_csv(out / "split.csv", index=False)
    assert split.public_id.is_unique
    print(pd.crosstab(insts.merge(split, on="public_id").split, insts.label_code, margins=True))
