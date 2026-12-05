"""Matice susednosti grafu letísk pre TGCN (osoba B).

Uzly v pevnom poradí config['nodes'] = [SEA, PDX, SFO, SJC, LAX, SAN].

  adj_chain.npy    [6, 6] float32 – reťazec zo zadania SEA–PDX–SFO–SJC–LAX–SAN (0/1, symetrická)
  adj_dist.npy     [6, 6] float32 – Gaussovo jadro z haversinovej vzdialenosti
                                    W_ij = exp(-d_ij² / σ²), σ = smer. odchýlka vzdialeností,
                                    hodnoty < κ = 0,1 sa nulujú (riedky graf)
  adj_flights.npy  [6, 6] float32 – počet plánovaných letov medzi dvojicami v roku 2018
                                    (oba smery spolu, symetrická), škálované na [0, 1] delením maximom
  adj_flights_directed.npy [6, 6] – počet letov i -> j (riadok = Origin, stĺpec = Dest), nenormalizované
  distance_km.npy  [6, 6] float32 – haversinova vzdialenosť staníc (km)
  adj_meta.json                   – poradie uzlov, súradnice, σ, κ, surové počty letov, popis

Konvencia: diagonála je 0 (bez slučiek). GCN vrstva v TGCN (PyTorch Geometric Temporal) si
slučky pridáva sama (add_self_loops) a maticu symetricky normalizuje D^-1/2 (A + I) D^-1/2,
preto tu ukladáme surové váhy. Prevod na edge_index / edge_weight: funkcia to_edge_index().

Spustenie:  python -m src.graph.adjacency
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.config import NODES, STATIONS, path

EARTH_RADIUS_KM = 6371.0088
KAPPA = 0.1  # prah pre adj_dist


# ---------------------------------------------------------------------------
# vstupy
# ---------------------------------------------------------------------------
def station_coords() -> pd.DataFrame:
    """Súradnice meteostaníc letísk (KSEA, ...) z udalostí počasia, v poradí NODES."""
    w = pd.read_csv(path("interim") / "weather_events_6.csv",
                    usecols=["AirportCode", "LocationLat", "LocationLng"])
    c = w.groupby("AirportCode")[["LocationLat", "LocationLng"]].median()
    rows = [(n, STATIONS[n], *c.loc[STATIONS[n]]) for n in NODES]
    return pd.DataFrame(rows, columns=["airport", "station", "lat", "lon"]).set_index("airport")


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Matica vzdialeností po povrchu Zeme (km) medzi všetkými dvojicami bodov."""
    phi, lam = np.radians(lat), np.radians(lon)
    dphi = phi[:, None] - phi[None, :]
    dlam = lam[:, None] - lam[None, :]
    a = np.sin(dphi / 2) ** 2 + np.cos(phi[:, None]) * np.cos(phi[None, :]) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# matice
# ---------------------------------------------------------------------------
def adj_chain() -> np.ndarray:
    """Reťazec SEA–PDX–SFO–SJC–LAX–SAN: susedia v poradí NODES majú váhu 1."""
    n = len(NODES)
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1.0
    return A


def adj_dist(D: np.ndarray, kappa: float = KAPPA) -> tuple[np.ndarray, float]:
    """Gaussovo jadro exp(-d²/σ²); σ = smerodajná odchýlka vzdialeností mimo diagonály."""
    off = ~np.eye(len(D), dtype=bool)
    sigma = float(D[off].std())
    W = np.exp(-(D ** 2) / sigma ** 2)
    W[W < kappa] = 0.0
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32), sigma


def flight_counts() -> np.ndarray:
    """Počet plánovaných letov i -> j medzi 6 letiskami v roku 2018 (vrátane zrušených –
    letový plán je známy vopred, takže nejde o únik informácie z cieľa)."""
    f = pd.read_parquet(path("interim") / "flights_clean.parquet", columns=["Origin", "Dest"])
    f = f[f["Origin"].isin(NODES) & f["Dest"].isin(NODES)]
    C = pd.crosstab(f["Origin"], f["Dest"]).reindex(index=NODES, columns=NODES, fill_value=0)
    M = C.to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(M, 0.0)
    return M


def adj_flights(M: np.ndarray) -> np.ndarray:
    """Symetrická matica letov (oba smery spolu) škálovaná na [0, 1]."""
    S = M + M.T
    return (S / S.max()).astype(np.float32)


# ---------------------------------------------------------------------------
# pomocné funkcie pre modely
# ---------------------------------------------------------------------------
def load_adj(name: str) -> np.ndarray:
    """Načíta data/processed/adj_<name>.npy (name: chain | dist | flights | identity)."""
    if name == "identity":  # ablácia A = I (bez priestoru)
        return np.zeros((len(NODES), len(NODES)), dtype=np.float32)
    return np.load(path("processed") / f"adj_{name}.npy")


def to_edge_index(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prevod matice na (edge_index [2, E] int64, edge_weight [E] float32) pre PyTorch Geometric."""
    src, dst = np.nonzero(A)
    return np.stack([src, dst]).astype(np.int64), A[src, dst].astype(np.float32)


# ---------------------------------------------------------------------------
def main() -> None:
    out = path("processed")
    coords = station_coords()
    D = haversine_matrix(coords["lat"].to_numpy(), coords["lon"].to_numpy()).astype(np.float32)

    A_chain = adj_chain()
    A_dist, sigma = adj_dist(D)
    M = flight_counts()
    A_flights = adj_flights(M)

    for name, A in [("adj_chain", A_chain), ("adj_dist", A_dist), ("adj_flights", A_flights),
                    ("adj_flights_directed", M.astype(np.float32)), ("distance_km", D)]:
        assert A.shape == (len(NODES), len(NODES))
        np.save(out / f"{name}.npy", A)

    meta = {
        "nodes": NODES,
        "coords": coords.reset_index().to_dict(orient="records"),
        "diagonal": "0 (bez slučiek; GCN si pridá A + I sám)",
        "adj_chain": "reťazec SEA–PDX–SFO–SJC–LAX–SAN, váha 1",
        "adj_dist": {"formula": "exp(-d^2 / sigma^2), < kappa -> 0", "sigma_km": round(sigma, 1),
                     "kappa": KAPPA},
        "adj_flights": "(N_ij + N_ji) / max, N_ij = počet plánovaných letov i -> j v roku 2018",
        "flights_directed_counts": {o: {d: int(M[i, j]) for j, d in enumerate(NODES)}
                                    for i, o in enumerate(NODES)},
        "identity": "ablácia A = I: load_adj('identity') vráti nulovú maticu (GCN pridá iba slučky)",
    }
    with open(out / "adj_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    pd.set_option("display.width", 140)
    fmt = lambda A: pd.DataFrame(A, index=NODES, columns=NODES).round(3)
    print("Vzdialenosť (km):\n", fmt(D).round(0))
    print(f"\nadj_chain:\n{fmt(A_chain)}")
    print(f"\nadj_dist (σ = {sigma:.1f} km, κ = {KAPPA}):\n{fmt(A_dist)}")
    print(f"\nLety i -> j (2018):\n{fmt(M).astype(int)}")
    print(f"\nadj_flights:\n{fmt(A_flights)}")
    print(f"\nUložené do {out}")


if __name__ == "__main__":
    main()
