"""Mriežka 17 × 9 pre ConvLSTM a CNN-LSTM (osoba D): X_grid*.npy a GridDataset.

    python -m src.data.grid        # grid_index.json, X_grid.npy (E1), X_grid_E2.npy (E2), ~5 s

E1 = príznaky letísk v ich bunkách + časové príznaky; E2 = E1 + počasie z okolitých staníc.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.config import NODES, STATIONS, hours_index, load_config, path
from src.data.dataset import WindowDataset
from src.data.prepare import FEATURE_NAMES, HOURS_SINCE_CAP, MASKED_BY, NORMALIZE


# ========== stavba mriežky E1, E2
# Mriežka 17 × 9 (1° × 1°) pre ConvLSTM a CNN-LSTM.
#
#   E1 (X_grid.npy)     – 22 príznakov z X_nodes v bunkách 6 letísk + maska letísk. Nesie presne tie
#                         isté informácie ako vstup TGCN; časové príznaky sú na celej mape.
#   E2 (X_grid_E2.npy)  – kanály E1 (nezmenené) + počasie zo všetkých staníc regiónu agregované
#                         po bunkách + maska buniek so stanicou. E2 ⊃ E1, takže rozdiel E2 − E1
#                         je prínos počasia z okolia.
#
# Hodnoty sú nenormalizované (float16, aby bol súbor pod limitom GitHubu 100 MB).
# scaler_grid[_E2].json má pre každé rozdelenie mu = 0 a sigma = RMS z tréningu: škáluje sa bez
# centrovania, aby bunky bez letiska/stanice a neplatné hodiny ostali presne 0.
#
# Spustenie:  python -m src.data.grid

TIME_FEATURES = [f for f in FEATURE_NAMES if f.startswith(("hod_", "dow_", "doy_"))]
E1_CHANNELS = FEATURE_NAMES + ["is_airport"]
REGION_CHANNELS = ["reg_dazd_slaby", "reg_dazd_silny", "reg_hmla", "reg_sneh",   # podiel staníc v bunke
                   "reg_severity",            # maximum v bunke
                   "reg_precip_in", "reg_active_frac",   # priemer v bunke
                   "reg_hours_since_event"]   # minimum v bunke
REGION_NORMALIZE = REGION_CHANNELS[4:]
REGION_PRECIP_CAP = 1.0   # palec/h na stanicu; vyššie sú prevažne chyby (KGRF až 13,5), 199 z 262 090 záznamov
E2_CHANNELS = E1_CHANNELS + REGION_CHANNELS + ["has_station"]
VARIANTS = {"E1": ("X_grid.npy", "scaler_grid.json", E1_CHANNELS),
            "E2": ("X_grid_E2.npy", "scaler_grid_E2.json", E2_CHANNELS)}


def grid_shape() -> tuple[int, int]:
    g = load_config()["grid"]
    return (round((g["lat_max"] - g["lat_min"]) / g["cell_deg"]),
            round((g["lon_max"] - g["lon_min"]) / g["cell_deg"]))


def build_e1(X: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """X_nodes [T, 6, F] -> [T, F + 1, R, C]; mimo letísk 0 okrem časových príznakov."""
    R, Cc = grid_shape()
    G = np.zeros((X.shape[0], len(E1_CHANNELS), R, Cc), dtype=np.float32)
    for j, (r, c) in enumerate(cells):
        G[:, :X.shape[2], r, c] = X[:, j]
        G[:, -1, r, c] = 1
    for f in TIME_FEATURES:
        k = FEATURE_NAMES.index(f)
        G[:, k] = X[:, 0, k][:, None, None]
    return G


def station_panel(stations: pd.DataFrame) -> np.ndarray:
    """Riedka tabuľka stanica × hodina -> [T, S, 8] v poradí REGION_CHANNELS."""
    cfg = load_config()
    full = pd.date_range(cfg["period"]["weather_load_from"], cfg["period"]["end"], freq="h")
    w = pd.read_parquet(path("interim") / "weather_region_hourly.parquet")
    ti = full.get_indexer(pd.DatetimeIndex(w["hour"]))
    si = pd.Index(stations["AirportCode"]).get_indexer(w["AirportCode"])
    assert (ti >= 0).all() and (si >= 0).all()

    P = np.zeros((len(full), len(stations), len(REGION_CHANNELS)), dtype=np.float32)
    cat = np.zeros(P.shape[:2], dtype=int)   # bez záznamu = Jasno
    cat[ti, si] = w["weather_cat"]
    for c in range(1, 5):
        P[..., c - 1] = cat == c
    P[ti, si, 4] = w["severity"]
    P[ti, si, 5] = w["precip_in"].clip(upper=REGION_PRECIP_CAP)
    P[ti, si, 6] = w["active_min"] / 60

    # hodiny od poslednej udalosti – rovnaká definícia ako hours_since_event v X_nodes
    t = np.arange(len(full))[:, None]
    last = np.maximum.accumulate(np.where(cat > 0, t, -10_000), axis=0)
    P[..., 7] = np.minimum(t - last, HOURS_SINCE_CAP)
    return P[full.get_indexer(hours_index())]


def build_region(P: np.ndarray, stations: pd.DataFrame) -> np.ndarray:
    """Panel staníc -> [T, 9, R, C] (8 kanálov počasia + has_station)."""
    R, Cc = grid_shape()
    G = np.zeros((P.shape[0], len(REGION_CHANNELS) + 1, R, Cc), dtype=np.float32)
    for (r, c), ix in stations.reset_index(drop=True).groupby(["grid_row", "grid_col"]).indices.items():
        p = P[:, ix]
        G[:, :8, r, c] = p.mean(axis=1)
        G[:, 4, r, c] = p[..., 4].max(axis=1)
        G[:, 7, r, c] = p[..., 7].min(axis=1)
        G[:, 8, r, c] = 1
    return G


def build_scaler(G: np.ndarray, channels: list[str], cells: np.ndarray, split: dict) -> dict:
    """RMS z tréningových hodín v bunkách, kde je kanál pozorovaný (letiská / stanice)."""
    rows, cols = cells[:, 0], cells[:, 1]
    k = {f: i for i, f in enumerate(channels)}
    out = {"channels": channels, "splits": {}}
    for name, parts in split["splits"].items():
        tr = np.concatenate([np.arange(a, b + 1) for a, b in parts["train"]])
        sigma = np.ones(len(channels))
        for f in channels:
            if f in NORMALIZE:
                v = G[tr, k[f]][:, rows, cols]
                if f in MASKED_BY:
                    v = v[G[tr, k[MASKED_BY[f]]][:, rows, cols] > 0]
            elif f in REGION_NORMALIZE:
                v = G[tr, k[f]][:, G[0, k["has_station"]] > 0]
            else:
                continue
            rms = float(np.sqrt(np.mean(np.square(v, dtype=np.float64))))
            sigma[k[f]] = rms if rms > 1e-8 else 1.0
        out["splits"][name] = {"mu": [0.0] * len(channels), "sigma": sigma.tolist()}
    return out


def save_variant(variant: str, G: np.ndarray, cells: np.ndarray, split: dict) -> None:
    P = path("processed")
    gfile, sfile, channels = VARIANTS[variant]
    assert G.shape[1] == len(channels) and np.isfinite(G).all()
    G16 = G.astype(np.float16)
    assert np.isfinite(G16).all()   # žiadne pretečenie float16
    np.save(P / gfile, G16)
    with open(P / sfile, "w", encoding="utf-8") as fh:
        json.dump(build_scaler(G, channels, cells, split), fh, indent=2, ensure_ascii=False)
    print(variant, gfile, G16.shape, f"{G16.nbytes / 1e6:.0f} MB")


def write_grid_index() -> None:
    """Bunky mriežky 6 letísk (podľa ich meteostaníc) -> data/processed/grid_index.json."""
    st = pd.read_csv(path("interim") / "weather_stations_region.csv").set_index("AirportCode")
    cells = {n: [int(st.loc[STATIONS[n], "grid_row"]), int(st.loc[STATIONS[n], "grid_col"])] for n in NODES}
    (path("processed") / "grid_index.json").write_text(json.dumps(
        {"nodes": NODES, "cells": cells, "grid": load_config()["grid"],
         "note": "riadok 0 = sever (49° N), stĺpec 0 = západ (125° W); bunka 1° × 1°, polootvorené intervaly"},
        indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    write_grid_index()
    P = path("processed")
    X = np.load(P / "X_nodes.npy")
    with open(P / "grid_index.json", encoding="utf-8") as fh:
        index = json.load(fh)["cells"]
    with open(P / "split.json", encoding="utf-8") as fh:
        split = json.load(fh)
    cells = np.array([index[n] for n in NODES])

    stations = pd.read_csv(path("interim") / "weather_stations_region.csv")
    by_code = stations.set_index("AirportCode")
    for n in NODES:   # bunky letísk musia sedieť s bunkami ich staníc
        assert by_code.loc[STATIONS[n], ["grid_row", "grid_col"]].tolist() == index[n], n

    e1 = build_e1(X, cells)
    save_variant("E1", e1, cells, split)
    region = build_region(station_panel(stations), stations)
    save_variant("E2", np.concatenate([e1, region], axis=1), cells, split)
    print(f"stanice {len(stations)}, bunky so stanicou {int(region[0, 8].sum())} z {region[0, 8].size}")


# ========== GridDataset: okná nad mriežkou
# GridDataset – WindowDataset nad mriežkou s voľbou variantu E1 / E2.
#
#     ds = GridDataset("E2", split="main", part="train")
#     ds[0]["x"]        # [L, C, 17, 9]; C = 23 (E1) alebo 32 (E2)
#
# E1 dáva to isté ako WindowDataset(mode="grid"). Keras (channels_last) potrebuje os kanálov na
# konci: np.moveaxis(x, -3, -1).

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


if __name__ == "__main__":
    main()
