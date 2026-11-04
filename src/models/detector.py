"""Stage 1 model + whole-scan detection (sliding window -> connected components -> scored candidates)."""
from __future__ import annotations

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from scipy import ndimage

from src.data.dataset import window


def build_unet(channels: list[int], strides: list[int], num_res_units: int) -> UNet:
    return UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=channels, strides=strides,
                num_res_units=num_res_units)


@torch.no_grad()
def detect_scan(model: torch.nn.Module, hu_zyx: np.ndarray, hu_window: list[float], cfg: dict,
                device: torch.device, amp: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Returns (instance mask uint8 on the input grid, rows [{label_id, confidence, voxels}]).

    confidence = max probability inside the component; top `max_preds` components kept.
    """
    model.eval()
    x = torch.from_numpy(window(hu_zyx, *hu_window))[None, None]
    with torch.autocast(device.type, enabled=amp):
        prob = sliding_window_inference(x, cfg["roi"], cfg["sw_batch"], lambda t: torch.sigmoid(model(t)).float(),
                                        overlap=cfg["overlap"], mode="gaussian", sw_device=device, device="cpu")
    prob = prob[0, 0].numpy()
    cc, n = ndimage.label(prob > cfg["prob_thresh"])
    if n == 0:
        return np.zeros(prob.shape, np.uint8), []
    ids = np.arange(1, n + 1)
    sizes = ndimage.sum_labels(np.ones_like(cc, np.uint8), cc, ids)
    scores = ndimage.maximum(prob, cc, ids)
    keep = [i for i in np.argsort(-scores) if sizes[i] >= cfg["min_voxels"]][: cfg["max_preds"]]
    lut = np.zeros(n + 1, np.uint8)
    lut[ids[keep]] = np.arange(1, len(keep) + 1)
    cents = ndimage.center_of_mass(prob, cc, ids[keep]) if keep else []  # zyx, cached grid; Stage 2 crop centres
    rows = [{"label_id": j + 1, "confidence": float(scores[i]), "voxels": int(sizes[i]),
             "cz": float(c[0]), "cy": float(c[1]), "cx": float(c[2])} for j, (i, c) in enumerate(zip(keep, cents))]
    return lut[cc], rows
