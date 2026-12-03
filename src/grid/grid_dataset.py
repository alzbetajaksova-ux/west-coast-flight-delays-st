"""GridDataset – WindowDataset nad mriežkou s voľbou variantu E1 / E2.

    ds = GridDataset("E2", split="main", part="train")
    ds[0]["x"]        # [L, C, 17, 9]; C = 23 (E1) alebo 32 (E2)

E1 dáva to isté ako WindowDataset(mode="grid"). Keras (channels_last) potrebuje os kanálov na
konci: np.moveaxis(x, -3, -1).
"""
from __future__ import annotations

import json

import numpy as np

from src.data.config import path
from src.data.window_dataset import WindowDataset
from src.grid.build_grid import VARIANTS


class GridDataset(WindowDataset):
    def __init__(self, variant: str = "E1", normalize: bool = True, data_dir=None, **kw):
        super().__init__(mode="graph", normalize=normalize, data_dir=data_dir, **kw)
        self.mode, self.variant = "grid", variant
        P = path("processed") if data_dir is None else data_dir
        gfile, sfile, self.channels = VARIANTS[variant]
        G = np.load(P / gfile).astype(np.float32)
        if normalize:
            with open(P / sfile, encoding="utf-8") as fh:
                s = json.load(fh)["splits"][self.split]
            G /= np.array(s["sigma"], np.float32)[None, :, None, None]   # mu = 0
        self.X_grid = G
