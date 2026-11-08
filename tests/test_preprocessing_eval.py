import numpy as np
import pytest
import SimpleITK as sitk

from src.data.preprocessing import geometry, resample, to_original_grid
from src.evaluation.detection import evaluate_scans


def _ribfrac_like(arr: np.ndarray, spacing=(0.7, 0.7, 1.25)) -> sitk.Image:
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(spacing); im.SetOrigin((204.0, 211.5, -432.0)); im.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    return im


def _phys_centroid(im: sitk.Image, label: int) -> np.ndarray:
    z, y, x = np.argwhere(sitk.GetArrayViewFromImage(im) == label).mean(0)
    return np.array(im.TransformContinuousIndexToPhysicalPoint((float(x), float(y), float(z))))


def test_resample_preserves_physical_location_and_roundtrips():
    m = np.zeros((40, 60, 60), np.uint8)
    m[10:18, 20:34, 30:44] = 1
    m[30:34, 5:12, 5:12] = 2
    lbl = _ribfrac_like(m)
    r = resample(lbl, (1.0, 1.0, 1.0), is_label=True)
    assert r.GetSize() == (42, 42, 50)  # round(60*0.7)=42, round(40*1.25)=50
    for k in (1, 2):  # centroid stays put in mm (within one target voxel)
        assert np.linalg.norm(_phys_centroid(lbl, k) - _phys_centroid(r, k)) < 1.0
    back = to_original_grid(sitk.GetArrayFromImage(r), geometry(r), geometry(lbl))
    assert back.shape == m.shape
    for k in (1, 2):
        a, b = m == k, back == k
        assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.8


def test_resample_image_is_linear_and_float_safe():
    arr = np.full((20, 20, 20), 500, np.int32)
    out = sitk.GetArrayFromImage(resample(_ribfrac_like(arr), (1.0, 1.0, 1.0), is_label=False))
    assert np.allclose(out[2:-2, 2:-2, 2:-2], 500)


def _gt():
    g = np.zeros((30, 30, 30), np.uint8)
    g[2:8, 2:8, 2:8] = 1; g[15:20, 15:20, 15:20] = 2; g[22:26, 2:6, 2:6] = 3
    return g, {1: 1, 2: 3, 3: -1}


def test_official_eval_perfect_prediction():
    g, codes = _gt()
    rows = [{"label_id": k, "confidence": 0.9, "label_code": v} for k, v in codes.items()]
    r = evaluate_scans([("A", g, codes, g.copy(), rows)])
    assert r["average_recall"] == pytest.approx(1.0, abs=1e-6)
    assert r["prediction_aware_F1"] == pytest.approx(0.5, abs=1e-6)  # only 2 of 4 classes present -> F1=0 for the others


def test_official_eval_more_than_255_gt_total():
    g, codes = _gt()
    rows = [{"label_id": k, "confidence": 0.9, "label_code": v} for k, v in codes.items()]
    half = np.zeros_like(g); half[g == 1] = 1  # finds 1 of 3 per scan
    r = evaluate_scans([("A", g, codes, half, rows[:1])] * 100)  # 300 GT total
    assert max(r["recall"]) == pytest.approx(1 / 3, abs=1e-6)


def test_official_eval_empty_and_false_positive():
    g, codes = _gt()
    assert evaluate_scans([("A", g, codes, np.zeros_like(g), [])])["average_recall"] < 1e-6
    p = np.zeros_like(g); p[10:12, 25:28, 25:28] = 1  # touches nothing
    r = evaluate_scans([("A", g, codes, p, [{"label_id": 1, "confidence": 0.9, "label_code": 1}])])
    assert r["average_recall"] < 1e-6 and r["confusion_matrix"].loc["Displaced", "FP"] == 1


def test_rescore_matches_official_full_evaluation():
    from src.evaluation.detection import rescore
    g, codes = _gt()
    p = np.zeros_like(g); p[2:8, 2:8, 2:6] = 1; p[15:20, 15:20, 15:20] = 2; p[10:12, 25:28, 25:28] = 3
    p[24:26, 2:6, 2:6] = 4  # partial hit of an "ignore" GT (IoU 0.5)
    rows = [{"label_id": 1, "confidence": 0.9, "label_code": 1}, {"label_id": 2, "confidence": 0.6, "label_code": 2},
            {"label_id": 3, "confidence": 0.95, "label_code": 4}, {"label_id": 4, "confidence": 0.3, "label_code": 3}]
    full = evaluate_scans([("A", g, codes, p, rows), ("B", g, codes, np.zeros_like(g), [])])
    pm = full["per_scan"][0][1]
    preds = pm[["pred_label", "max_iou", "hit_label"]].rename(columns={"pred_label": "label_id"}).assign(
        public_id="A", prob=[r["confidence"] for r in rows], label_code=[r["label_code"] for r in rows])
    re = rescore(preds, {"A": codes, "B": codes}, ["A", "B"])
    assert re["recall"] == full["recall"] and re["fp"] == full["fp"]
    assert (re["confusion_matrix"].values == full["confusion_matrix"].values).all()
    assert re["macro_F1"] == full["macro_F1"]
