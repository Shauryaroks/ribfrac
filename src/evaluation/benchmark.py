"""Stage 2 inference efficiency: params, checkpoint size, GFLOPs, latency/throughput, peak GPU memory.
Fixed protocol: input [B,3,224,224] (post-resize), eval mode, AMP fp16 on GPU, 20 warm-up + 100 timed iters."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.models.classifier import build_classifier
from src.training.train_stage2 import load_config


@torch.no_grad()
def time_model(model, x: torch.Tensor, warmup: int, iters: int, amp: bool) -> float:
    """Mean seconds per forward."""
    sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
    with torch.autocast(x.device.type, enabled=amp):
        for _ in range(warmup):
            model(x)
        sync()
        t = time.perf_counter()
        for _ in range(iters):
            model(x)
        sync()
    return (time.perf_counter() - t) / iters


def bench(cfg_path: str, dev: str, warmup: int, iters: int) -> dict:
    cfg = load_config(cfg_path)
    model = build_classifier(cfg["model"], False, cfg["img_size"], **cfg.get("model_kwargs", {}))
    ck = Path(cfg["out_dir"]) / "best.pt"
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
    model.eval().to(dev)
    s = cfg["img_size"]
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.randn(1, 3, s, s, device=dev))
    weights_mb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / 2**20
    r = {"exp": Path(cfg["out_dir"]).name, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
         "weights_fp32_MB": weights_mb, "GMACs": fc.get_total_flops() / 2 / 1e9}
    amp = dev == "cuda"
    for b in (1, 64):
        x = torch.randn(b, 3, s, s, device=dev)
        if amp:
            torch.cuda.reset_peak_memory_stats()
        sec = time_model(model, x, warmup, iters if b == 1 else max(iters // 4, 10), amp)
        r[f"lat_b{b}_ms"] = sec * 1e3
        r[f"thr_b{b}_img_s"] = b / sec
        if amp:
            r[f"peak_mem_b{b}_MB"] = torch.cuda.max_memory_allocated() / 2**20
    cpu_model = model.float().cpu()
    r["lat_cpu_b1_ms"] = time_model(cpu_model, torch.randn(1, 3, s, s), 5, 30, False) * 1e3
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--out", default="results/stage2_efficiency.csv")
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)
    rows = [bench(c, "cuda", a.warmup, a.iters) for c in a.configs]
    df = pd.DataFrame(rows).round(3)
    df.to_csv(a.out, index=False)
    meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cpu_threads": 4,
            "precision_gpu": "fp16 autocast", "precision_cpu": "fp32", "input": "3x224x224",
            "warmup": a.warmup, "iters_b1": a.iters}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
