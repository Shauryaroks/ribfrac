"""Real-data check: cached (resampled) GT mapped back to the original grid must score ~perfectly
with the official evaluator. Skipped when the cache is absent. Run: pytest tests/test_real_roundtrip.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

from src.data.annotations import load_info
from src.data.preprocessing import to_original_grid
from src.evaluation.detection import evaluate_scans

CFG = yaml.safe_load(open("configs/dataset.yaml"))
PIDS = ["RibFrac1", "RibFrac150", "RibFrac300"]


@pytest.mark.skipif(not all((Path(CFG["processed_dir"]) / f"{p}.json").exists() for p in PIDS), reason="no cache")
def test_cached_labels_roundtrip_to_official_eval():
    info, cases = load_info(CFG["info_csv"]), []
    for pid in PIDS:
        meta = json.loads((Path(CFG["processed_dir"]) / f"{pid}.json").read_text())
        cached = np.load(Path(CFG["processed_dir"]) / f"{pid}_lbl.npy")
        back = to_original_grid(cached, meta["cached"], meta["original"])
        gt = sitk.GetArrayFromImage(sitk.ReadImage(f"{CFG['raw_dir']}/{pid}-label.nii.gz"))
        assert back.shape == gt.shape
        rows = [{"label_id": k, "confidence": 0.99, "label_code": v} for k, v in info[pid].items() if k in np.unique(back)]
        cases.append((pid, gt, info[pid], back, rows))
    r = evaluate_scans(cases)
    print(r["key_recall"], r["confusion_matrix"], sep="\n")
    assert r["average_recall"] > 0.97


@pytest.mark.skipif(not (Path(CFG["processed_dir"]) / "RibFrac1.json").exists(), reason="no cache")
def test_patch_dataset_positive_patches_contain_fracture():
    from src.data.dataset import PatchDataset
    ds = PatchDataset(["RibFrac1", "RibFrac2"], CFG["processed_dir"], [64, 64, 64], 1.0, 20, CFG["hu_window"], train=False)
    xs = [ds[i] for i in range(20)]
    assert all(x.shape == (1, 64, 64, 64) and 0 <= x.min() and x.max() <= 1 for x, _ in xs)
    assert all(y.sum() > 0 for _, y in xs)  # jitter is <= patch/4, so the centre voxel stays inside
    assert torch_equal(ds[3], ds[3])  # val patches deterministic


def torch_equal(a, b):
    return all((u == v).all() for u, v in zip(a, b))
