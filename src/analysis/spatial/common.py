"""Spoločné pomôcky pre priestorovú analýzu (osoba B).

Dáta berieme z panelu osoby A (src.analysis.temporal.common.panel), aby sa čísla zhodovali
s kapitolou 1. Výstupy idú do results/figures/B a results/tables/B.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from src.analysis.temporal.common import (AP_COLORS, CATS, CAT_COLORS, NODES, mean_ci, panel,  # noqa: F401
                                          plt, seasonal_anomaly)
from src.data.config import path
from src.graph.adjacency import haversine_matrix, load_adj, station_coords  # noqa: F401

FIG = path("results") / "figures" / "B"
TAB = path("results") / "tables" / "B"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ADJ_NAMES = ["chain", "dist", "flights"]
PAIRS = list(itertools.combinations(range(len(NODES)), 2))   # 15 dvojíc letísk
PERMS = np.array(list(itertools.permutations(range(len(NODES)))))  # všetkých 6! = 720 permutácií

KEY: dict = {}


def save_fig(fig, name: str) -> None:
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def save_tab(df: pd.DataFrame, name: str, index: bool = False) -> pd.DataFrame:
    df.to_csv(TAB / f"{name}.csv", index=index, float_format="%.4g")
    return df


def key(name: str, value):
    if isinstance(value, np.generic):
        value = value.item()
    KEY[name] = value
    return value


def dump_keys() -> None:
    f = TAB / "key_numbers.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    old.update(KEY)
    f.write_text(json.dumps(old, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def wide(p: pd.DataFrame, col: str) -> pd.DataFrame:
    """Panel -> tabuľka [8760 hodín × 6 letísk] v poradí NODES."""
    return p.pivot(index="t", columns="airport", values=col)[NODES]


def distance_km() -> np.ndarray:
    return np.load(path("processed") / "distance_km.npy")


def row_standardize(A: np.ndarray) -> np.ndarray:
    s = A.sum(1, keepdims=True)
    return np.divide(A, s, out=np.zeros_like(A, dtype=float), where=s > 0)


def mantel(M: np.ndarray, A: np.ndarray) -> tuple[float, float]:
    """Mantelov test: Pearsonova korelácia horných trojuholníkov dvoch matíc 6 × 6
    a presná permutačná p-hodnota (všetkých 720 permutácií uzlov, jednostranná r > 0)."""
    iu = np.triu_indices(len(M), 1)
    r0 = np.corrcoef(M[iu], A[iu])[0, 1]
    rs = np.array([np.corrcoef(M[np.ix_(q, q)][iu], A[iu])[0, 1] for q in PERMS])
    return float(r0), float((rs >= r0 - 1e-12).mean())
