"""In-memory wrapper around the vendored official RibFrac evaluation (no NIfTI round-trip).

Inputs per scan, on the ORIGINAL voxel grid:
  gt_label   : instance mask (uint8, ids 1..n), gt_codes {label_id: label_code}
  pred_label : instance mask (uint8, ids 1..m, m <= 255), pred rows [{label_id, confidence, label_code}]
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.evaluation.ribfrac_official.evaluation import (
    DEFAULT_KEY_FP, _calculate_f1, _get_clf_confusion_matrix, clf_conf_mat_cols, clf_conf_mat_rows, evaluate_single_prediction, froc,
    label_code_dict,
)


def _info(pid: str, rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["label_id", "confidence", "label_code"]).assign(public_id=pid)
    df["label_code"] = df["label_code"].map(label_code_dict)
    return df


def evaluate_scans(cases: Iterable[tuple[str, np.ndarray, dict[int, int], np.ndarray, list[dict]]]) -> dict:
    """cases: [(public_id, gt_label, gt_codes, pred_label, pred_rows)] -> official metrics dict."""
    res, pids = [], []
    for pid, gt, gt_codes, pred, pred_rows in cases:
        pids.append(pid)
        gt_info = _info(pid, [{"label_id": 0, "confidence": 1, "label_code": 0}]
                        + [{"label_id": k, "confidence": 1, "label_code": v} for k, v in gt_codes.items()])
        res.append(evaluate_single_prediction(gt, pred, gt_info, _info(pid, pred_rows)))
    return _summarize(pids, [r[0] for r in res], [int(r[1]) for r in res], [r[2] for r in res])


def _summarize(pids: list[str], pms: list[pd.DataFrame], num_gts: list[int], confs: list[pd.DataFrame]) -> dict:
    # num_gts must be python ints: official code returns np.uint8 and under NumPy 2 its sum() wraps at 256
    fp, recall, key_recall, avg_recall = froc(pms, num_gts)
    conf = pd.DataFrame(np.sum([c.values for c in confs], axis=0), index=clf_conf_mat_rows, columns=clf_conf_mat_cols)
    f1_total, f1_target, f1_pred = _calculate_f1(conf)
    return {"per_scan": list(zip(pids, pms, num_gts)), "fp": fp, "recall": recall,
            "key_recall": dict(zip(DEFAULT_KEY_FP, key_recall)), "average_recall": avg_recall,
            "confusion_matrix": conf, "macro_F1": f1_total, "target_aware_F1": f1_target,
            "prediction_aware_F1": f1_pred}


def rescore(preds: pd.DataFrame, gt_codes: dict[str, dict[int, int]], pids: list[str]) -> dict:
    """Official metrics for re-scored candidates, reusing their saved official match (max_iou, hit_label).

    preds columns: public_id, label_id, max_iou, hit_label, prob (new confidence), label_code (new class, -1 = none).
    Masks are unchanged, so this equals running the official evaluation with the new csv.
    """
    pms, num_gts, confs = [], [], []
    for pid in pids:
        codes = gt_codes[pid]
        gt_info = _info(pid, [{"label_id": 0, "confidence": 1, "label_code": 0}]
                        + [{"label_id": k, "confidence": 1, "label_code": v} for k, v in codes.items()])
        names = dict(zip(gt_info.label_id, gt_info.label_code))
        d = preds[preds.public_id == pid]
        pm = pd.DataFrame() if d.empty else pd.DataFrame({
            "pred_label": d.label_id.to_numpy(), "max_iou": d.max_iou.to_numpy(),
            "hit_label": d.hit_label.astype(int).to_numpy(), "prob": d.prob.to_numpy(),
            "pred_class": d.label_code.map(label_code_dict).to_numpy(),
            "gt_class": [names.get(int(h), "FP") for h in d.hit_label], "num_gt": len(codes)})
        pms.append(pm); num_gts.append(len(codes)); confs.append(_get_clf_confusion_matrix(gt_info, pm))
    return _summarize(pids, pms, num_gts, confs)
