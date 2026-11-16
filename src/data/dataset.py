"""3D patch dataset over the cached 1 mm volumes (memory-mapped; nothing is loaded whole)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def window(hu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return ((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32)


class PatchDataset(Dataset):
    """Each item: random scan, then a patch centred on a fracture voxel (pos_fraction) or uniformly.

    Target = binary fracture mask (every instance, including label_code -1).
    Train: randomness from the per-worker torch seed (reproducible given the global seed).
    Val (train=False): item i is always the same patch.
    """

    def __init__(self, pids: list[str], proc_dir: str, patch: list[int], pos_fraction: float, n_samples: int,
                 hu_window: list[float], train: bool, seed: int = 0, max_fg_coords: int = 5000):
        self.dir, self.pids, self.patch = Path(proc_dir), list(pids), np.array(patch)
        self.pos_fraction, self.n, self.win, self.train, self.seed = pos_fraction, n_samples, hu_window, train, seed
        rng = np.random.default_rng(seed)
        self.fg = []  # ponytail: subsampled fracture voxel coords per scan, enough for centre sampling
        for p in self.pids:
            c = np.argwhere(np.load(self.dir / f"{p}_lbl.npy", mmap_mode="r")[:] > 0)
            self.fg.append(c[rng.choice(len(c), min(len(c), max_fg_coords), replace=False)])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng((torch.initial_seed() % 2**32, i) if self.train else (self.seed, i))
        k = rng.integers(len(self.pids))
        img = np.load(self.dir / f"{self.pids[k]}_img.npy", mmap_mode="r")
        lbl = np.load(self.dir / f"{self.pids[k]}_lbl.npy", mmap_mode="r")
        shape = np.array(img.shape)
        if rng.random() < self.pos_fraction:
            centre = self.fg[k][rng.integers(len(self.fg[k]))] + rng.integers(-self.patch // 4, self.patch // 4 + 1)
        else:
            centre = rng.integers(0, shape)
        s = np.clip(centre - self.patch // 2, 0, shape - self.patch)
        sl = tuple(slice(a, a + b) for a, b in zip(s, self.patch))
        x, y = window(img[sl], *self.win), (lbl[sl] > 0).astype(np.float32)
        if self.train and rng.random() < 0.5:  # left-right flip: ribs are bilaterally symmetric
            x, y = x[..., ::-1], y[..., ::-1]
        return torch.from_numpy(x.copy())[None], torch.from_numpy(y.copy())[None]
