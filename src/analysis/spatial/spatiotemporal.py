"""B5–B7 – priestorovo-časové závislosti (osoba B).

B5  krížové korelácie s posunom: počasie na letisku i v čase t vs. anomália meškania na letisku j
    v čase t+k (k = 0..24 h); podmienená verzia iba pre hodiny, keď je na j celé okno Jasno
    (oddelí účinok cudzieho počasia od vlastného); nulové rozdelenie z kruhových posunov o celé dni
B6  advekcia: hodinové krížové korelácie zrážok 2016–2022 medzi letiskami (k = −48..48 h),
    posun maxima (kladný = sever predbieha juh), odhad rýchlosti, stabilita po rokoch;
    denná korelácia s posunom 1 deň (overenie čísel z PDF)
B7  empirický priestorovo-časový semivariogram γ(h, u) (prednáška 06) pre štandardizovanú
    anomáliu meškania a závažnosť počasia; separabilita ρ(h, u) vs. ρ(h, 0)·ρ(0, u)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.spatial.common import NODES, distance_km, key, panel, path, plt, save_fig, save_tab, wide
from src.analysis.spatial.spatial import _anomaly_panel
from src.data.config import STATIONS

RNG = np.random.default_rng(7)
MAX_LAG = 24
N_NULL = 200
PRECIP_TYPES = ["Rain", "Snow", "Storm", "Hail", "Precipitation"]   # hmla je lokálna, do advekcie nepatrí


def _corr_lag(x: np.ndarray, y: np.ndarray, k: int, sel: np.ndarray | None = None) -> tuple[float, int]:
    """corr(x[t], y[t+k]) cez platné t (y nie NaN, voliteľne sel[t] True)."""
    if k > 0:
        a, b = x[:-k], y[k:]
        s = sel[:-k] if sel is not None else None
    elif k < 0:
        a, b = x[-k:], y[:k]
        s = sel[-k:] if sel is not None else None
    else:
        a, b, s = x, y, sel
    ok = np.isfinite(a) & np.isfinite(b)
    if s is not None:
        ok &= s
    if ok.sum() < 30 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


# ---------------------------------------------------------------------------
# B5 – krížové korelácie s posunom (počasie i -> meškanie j)
# ---------------------------------------------------------------------------
def b5_cross_correlation(p: pd.DataFrame) -> None:
    sev = wide(p, "severity").to_numpy(float)
    cat = wide(p, "cat").to_numpy()
    A = np.where(wide(p, "valid").to_numpy(bool), wide(p, "anom").to_numpy(float), np.nan)
    T, n = A.shape
    clear = cat == 0

    rows = []
    for i, si in enumerate(NODES):
        for j, sj in enumerate(NODES):
            # nulové rozdelenie: počasie posunuté kruhovo o 7–358 dní (zachová autokoreláciu oboch radov)
            null = []
            for s in RNG.integers(7, 359, N_NULL) * 24:
                r, _ = _corr_lag(np.roll(sev[:, i], s), A[:, j], 0)
                null.append(abs(r))
            thr = float(np.nanquantile(null, 0.95))
            for k in range(MAX_LAG + 1):
                r, m = _corr_lag(sev[:, i], A[:, j], k)
                # j je Jasno v celom okne t..t+k
                win = np.ones(T, bool)
                for d in range(k + 1):
                    win[: T - d] &= clear[d:, j]
                win[T - k:] = False
                rc, mc = _corr_lag(sev[:, i], A[:, j], k, sel=win) if i != j else (np.nan, 0)
                rows.append({"počasie": si, "meškanie": sj, "posun h": k, "r": r, "n": m,
                             "r (j Jasno)": rc, "n (j Jasno)": mc, "prah 95 % (|r|, posuny)": thr})
    t = save_tab(pd.DataFrame(rows), "B5_krizove_korelacie")

    # súhrn: maximum cez posun pre každú dvojicu
    g = t.loc[t.groupby(["počasie", "meškanie"])["r"].idxmax()]
    gc = t[t["počasie"] != t["meškanie"]]
    gc = gc.loc[gc.groupby(["počasie", "meškanie"])["r (j Jasno)"].idxmax()]
    summ = g[["počasie", "meškanie", "posun h", "r", "prah 95 % (|r|, posuny)"]].rename(
        columns={"posun h": "posun max", "r": "r max"}).merge(
        gc[["počasie", "meškanie", "posun h", "r (j Jasno)"]].rename(
            columns={"posun h": "posun max (j Jasno)", "r (j Jasno)": "r max (j Jasno)"}),
        on=["počasie", "meškanie"], how="left")
    summ["významné"] = summ["r max"] > summ["prah 95 % (|r|, posuny)"]
    summ["významné (j Jasno)"] = summ["r max (j Jasno)"] > summ["prah 95 % (|r|, posuny)"]
    save_tab(summ, "B5_krizove_korelacie_suhrn")
    key("B5_max", {f"{r['počasie']}->{r['meškanie']}": [round(r["r max"], 3), int(r["posun max"]),
                                                        None if pd.isna(r["r max (j Jasno)"]) else
                                                        round(r["r max (j Jasno)"], 3),
                                                        round(r["prah 95 % (|r|, posuny)"], 3)]
                   for _, r in summ.iterrows()})

    # obrázok
    def mat(col):
        return summ.pivot(index="počasie", columns="meškanie", values=col).reindex(index=NODES, columns=NODES)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, col, lagcol, sigcol, title in [
        (axes[0, 0], "r max", "posun max", "významné", "max_k corr(počasie_i(t), meškanie_j(t+k)), k = 0..24 h"),
        (axes[0, 1], "r max (j Jasno)", "posun max (j Jasno)", "významné (j Jasno)",
         "To isté, iba hodiny keď je na letisku j Jasno\n(účinok cudzieho počasia)")]:
        M, L, S = mat(col), mat(lagcol), mat(sigcol)
        im = ax.imshow(M.to_numpy(float), cmap="Reds", vmin=0, vmax=0.3)
        ax.grid(False)
        ax.set_xticks(range(n), NODES); ax.set_yticks(range(n), NODES)
        ax.set(xlabel="meškanie na letisku j", ylabel="počasie na letisku i", title=title)
        for a in range(n):
            for b in range(n):
                v = M.iat[a, b]
                if np.isfinite(v):
                    ax.text(b, a, f"{v:.2f}{'*' if S.iat[a, b] else ''}\nk={int(L.iat[a, b])} h",
                            ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, label="r (* > 95 % prah z kruhových posunov)")

    for ax, src in [(axes[1, 0], "SFO"), (axes[1, 1], "SEA")]:
        for sj in NODES:
            s = t[(t["počasie"] == src) & (t["meškanie"] == sj)]
            ax.plot(s["posun h"], s["r"], marker="o", ms=3, label=sj, lw=2.5 if sj == src else 1.2)
        thr = t[(t["počasie"] == src)]["prah 95 % (|r|, posuny)"].median()
        ax.axhspan(-thr, thr, color="gray", alpha=0.15, label="95 % nulové pásmo")
        ax.set(xlabel="posun k (h)", ylabel="r", title=f"Počasie v {src} → meškanie na letiskách o k hodín")
        ax.legend(fontsize=8, ncol=2)
    save_fig(fig, "B5_krizove_korelacie")


# ---------------------------------------------------------------------------
# B6 – advekcia sever -> juh
# ---------------------------------------------------------------------------
def _precip_hourly_2016_2022() -> pd.DataFrame:
    """Hodinový indikátor zrážkovej udalosti (aktívna v hodine) pre 6 letísk, UTC, 2016–2022."""
    e = pd.read_csv(path("interim") / "weather_events_6.csv", parse_dates=["start", "end"])
    e = e[e["Type"].isin(PRECIP_TYPES)]
    inv = {v: k for k, v in STATIONS.items()}
    idx = pd.date_range("2016-01-01", "2022-12-31 23:00", freq="h")
    out = pd.DataFrame(0.0, index=idx, columns=NODES)
    for _, r in e.iterrows():
        h0, h1 = r["start"].floor("h"), (r["end"] - pd.Timedelta(seconds=1)).floor("h")
        out.loc[h0:h1, inv[r["AirportCode"]]] = 1.0
    return out


ADV_PAIRS = [("SEA", "PDX"), ("PDX", "SFO"), ("SFO", "SJC"), ("SJC", "LAX"), ("LAX", "SAN"),
             ("SEA", "SFO"), ("PDX", "LAX"), ("SFO", "LAX"), ("SFO", "SAN"), ("SEA", "SAN")]


def _asym(r: np.ndarray, lags: np.ndarray) -> float:
    """(Σ r(+1..+24) − Σ r(−24..−1)) / (|Σ r(+1..+24)| + |Σ r(−24..−1)|) ∈ [−1, 1]."""
    pos = np.nansum(r[(lags >= 1) & (lags <= 24)])
    neg = np.nansum(r[(lags <= -1) & (lags >= -24)])
    return float((pos - neg) / (abs(pos) + abs(neg)))


def b6_advection() -> None:
    P = _precip_hourly_2016_2022()
    D = distance_km()
    lags = np.arange(-48, 49)
    rows, prof, yrs = [], {}, []
    for a, b in ADV_PAIRS:
        x, y = P[a].to_numpy(), P[b].to_numpy()
        r = np.array([_corr_lag(x, y, k)[0] for k in lags])
        prof[(a, b)] = r
        kmax = int(lags[np.nanargmax(r)])
        pos = np.nansum(r[(lags >= 1) & (lags <= 24)])
        neg = np.nansum(r[(lags <= -1) & (lags >= -24)])
        dkm = D[NODES.index(a), NODES.index(b)]
        rows.append({"sever": a, "juh": b, "vzdialenosť km": dkm, "r(0)": r[lags == 0][0],
                     "posun maxima h": kmax, "r max": np.nanmax(r),
                     "Σ r(+1..+24) sever→juh": pos, "Σ r(−24..−1) juh→sever": neg,
                     "asymetria": (pos - neg) / (abs(pos) + abs(neg)),
                     "rýchlosť km/h": dkm / kmax if kmax > 0 else np.nan})
        for yr in range(2016, 2023):
            sel = P.index.year == yr
            ry = np.array([_corr_lag(x[sel], y[sel], k)[0] for k in lags])
            yrs.append({"sever": a, "juh": b, "rok": yr, "posun maxima h": int(lags[np.nanargmax(ry)]),
                        "asymetria": _asym(ry, lags)})
    t = save_tab(pd.DataFrame(rows), "B6_advekcia")
    ty = save_tab(pd.DataFrame(yrs), "B6_advekcia_po_rokoch")
    agg = ty.groupby(["sever", "juh"]).agg(rokov_kladna_asymetria=("asymetria", lambda s: int((s > 0).sum())),
                                           posun_min=("posun maxima h", "min"),
                                           posun_max=("posun maxima h", "max")).reset_index()
    t = t.merge(agg, on=["sever", "juh"])
    save_tab(t, "B6_advekcia")

    # denná korelácia s posunom 1 deň (zhoda s PDF: SJC→LAX 0,35 vs. LAX→SJC 0,24)
    Pd = P.resample("D").max()
    drows = []
    for a, b in ADV_PAIRS:
        drows.append({"dvojica": f"{a}–{b}", "r(0)": Pd[a].corr(Pd[b]),
                      "sever(t) → juh(t+1)": Pd[a].corr(Pd[b].shift(-1)),
                      "juh(t) → sever(t+1)": Pd[b].corr(Pd[a].shift(-1))})
    dt = save_tab(pd.DataFrame(drows), "B6_advekcia_denne")
    key("B6_advekcia", {f"{r['sever']}->{r['juh']}": {"posun h": int(r["posun maxima h"]),
                                                      "asymetria": round(r["asymetria"], 3),
                                                      "rýchlosť km/h": None if pd.isna(r["rýchlosť km/h"])
                                                      else round(r["rýchlosť km/h"], 1),
                                                      "rokov s kladnou asymetriou (z 7)":
                                                          int(r["rokov_kladna_asymetria"])}
                        for _, r in t.iterrows()})
    key("B6_denne", {r["dvojica"]: [round(r["sever(t) → juh(t+1)"], 3), round(r["juh(t) → sever(t+1)"], 3)]
                     for _, r in dt.iterrows()})

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    for a, b in ADV_PAIRS[:5]:
        ax.plot(lags, prof[(a, b)], label=f"{a} → {b}")
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="posun k (h); kladný = zrážky na severe skôr", ylabel="corr(sever(t), juh(t+k))",
           title="Krížová korelácia zrážok 2016–2022 – susedia v reťazci")
    ax.legend(fontsize=8)
    ax = axes[1]
    for a, b in ADV_PAIRS[5:]:
        ax.plot(lags, prof[(a, b)], label=f"{a} → {b}")
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="posun k (h)", ylabel="r", title="Vzdialenejšie dvojice")
    ax.legend(fontsize=8)
    ax = axes[2]
    x = np.arange(len(t))
    weak = t["r max"] < 0.05   # korelácie blízko nuly -> index asymetrie nemá zmysel
    ax.bar(x, t["asymetria"], color=["lightgray" if w else ("tab:blue" if v > 0 else "tab:red")
                                     for v, w in zip(t["asymetria"], weak)])
    for xi, w in zip(x, weak):
        if w:
            ax.text(xi, 0.5, "r max < 0,05\nnespoľahlivé", ha="center", fontsize=7, rotation=90)
    for xi, (_, r) in zip(x, t.iterrows()):
        ax.text(xi, r["asymetria"] + (0.01 if r["asymetria"] >= 0 else -0.01),
                f"{int(r['rokov_kladna_asymetria'])}/7", ha="center",
                va="bottom" if r["asymetria"] >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [f"{a}→{b}" for a, b in zip(t["sever"], t["juh"])], rotation=45, ha="right")
    ax.set(ylabel="(Σ r(+1..24) − Σ r(−24..−1)) / súčet",
           title="Asymetria: kladná = sever predbieha juh\n(číslo = rokov z 7 s kladnou asymetriou)")
    save_fig(fig, "B6_advekcia")


# ---------------------------------------------------------------------------
# B7 – priestorovo-časový semivariogram a separabilita
# ---------------------------------------------------------------------------
H_BINS = [(-1, 1, "0"), (1, 100, "49"), (100, 300, "175–207"), (300, 800, "497–719"),
          (800, 1200, "887–1122"), (1200, 1800, "1345–1692")]
U_LAGS = np.arange(0, 25)


def _standardize(X: np.ndarray) -> np.ndarray:
    return (X - np.nanmean(X, 0)) / np.nanstd(X, 0)


def st_semivariogram(Z: np.ndarray, D: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """γ(h, u) = 1/(2 N(h,u)) Σ (Z(s_i, t) − Z(s_j, t+u))² cez dvojice (i, j) v triede vzdialenosti h
    (obe poradia, i = j pre h = 0) a časy t, kde sú obe hodnoty platné."""
    n = Z.shape[1]
    G = np.full((len(H_BINS), len(U_LAGS)), np.nan)
    N = np.zeros_like(G)
    rows = []
    for hb, (lo, hi, lab) in enumerate(H_BINS):
        pairs = [(i, j) for i in range(n) for j in range(n) if lo < D[i, j] <= hi or (lo < 0 and i == j)]
        for ui, u in enumerate(U_LAGS):
            s, c = 0.0, 0
            for i, j in pairs:
                a = Z[: len(Z) - u, i] if u else Z[:, i]
                b = Z[u:, j]
                ok = np.isfinite(a) & np.isfinite(b)
                s += ((a[ok] - b[ok]) ** 2).sum()
                c += ok.sum()
            G[hb, ui] = s / (2 * c)
            N[hb, ui] = c
            rows.append({"h trieda (km)": lab, "u (h)": int(u), "gamma": G[hb, ui], "N": int(c),
                         "dvojíc": len(pairs)})
    return pd.DataFrame(rows), G, N


def _nonsep_index(Z: np.ndarray, D: np.ndarray, us=(1, 3, 6, 12, 24)) -> float:
    """Priemer ρ(h,u) − ρ(h,0)·ρ(0,u)/ρ(0,0) cez h > 0 a vybrané u (0 = separabilné)."""
    global U_LAGS
    keep = U_LAGS
    U_LAGS = np.array([0, *us])
    try:
        _, G, _ = st_semivariogram(Z, D)
    finally:
        U_LAGS = keep
    R = 1 - G
    return float(np.nanmean((R - np.outer(R[:, 0], R[0, :]) / R[0, 0])[1:, 1:]))


def nonsep_bootstrap(Z: np.ndarray, D: np.ndarray, reps: int = 100, block: int = 168) -> tuple[float, float, float]:
    """Blokový bootstrap (bloky = týždne) indexu neseparability; vracia (odhad, 2,5 %, 97,5 %)."""
    est = _nonsep_index(Z, D)
    nb = len(Z) // block
    blocks = [Z[b * block:(b + 1) * block] for b in range(nb)]
    vals = []
    for _ in range(reps):
        idx = RNG.integers(0, nb, nb)
        Zb = np.concatenate([blocks[i] for i in idx])
        vals.append(_nonsep_index(Zb, D))
    return est, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def b7_semivariogram(p: pd.DataFrame) -> None:
    D = distance_km()
    valid = wide(p, "valid").to_numpy(bool)
    variables = {
        "anomália meškania": _standardize(np.where(valid, wide(p, "anom").to_numpy(float), np.nan)),
        "závažnosť počasia": _standardize(wide(p, "severity").to_numpy(float)),
    }
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    sep_rows = []
    for r_, (vname, Z) in enumerate(variables.items()):
        tab, G, N = st_semivariogram(Z, D)
        save_tab(tab.assign(premenná=vname), f"B7_semivariogram_{'meskanie' if r_ == 0 else 'pocasie'}")
        # Z je štandardizované (rozptyl 1) -> ρ(h, u) ≈ 1 − γ(h, u)
        R = 1 - G
        Rsep = np.outer(R[:, 0], R[0, :]) / R[0, 0]
        diff = R - Rsep
        for hb, (_, _, lab) in enumerate(H_BINS[1:], start=1):
            for u in [1, 3, 6, 12, 24]:
                sep_rows.append({"premenná": vname, "h trieda (km)": lab, "u (h)": u,
                                 "ρ(h,u)": R[hb, u], "ρ(h,0)·ρ(0,u)": Rsep[hb, u], "rozdiel": diff[hb, u]})
        est, lo, hi = nonsep_bootstrap(Z, D)
        key(f"B7_{vname}", {"gamma(h,0)": dict(zip([b[2] for b in H_BINS], np.round(G[:, 0], 3))),
                            "gamma(0,u) u=1,3,6,24": [round(G[0, u], 3) for u in [1, 3, 6, 24]],
                            "index_neseparability (u=1,3,6,12,24) [odhad, 2.5 %, 97.5 %]":
                                [round(est, 4), round(lo, 4), round(hi, 4)],
                            "rozdiel_nesep_max_abs": round(float(np.nanmax(np.abs(diff[1:, 1:]))), 4)})

        ax = axes[r_, 0]
        im = ax.imshow(G, aspect="auto", cmap="viridis", origin="lower")
        ax.set_yticks(range(len(H_BINS)), [b[2] for b in H_BINS])
        ax.set(xlabel="časový posun u (h)", ylabel="vzdialenosť h (km)",
               title=f"γ(h, u) – {vname} (štandardizované)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[r_, 1]
        for hb, (_, _, lab) in enumerate(H_BINS):
            ax.plot(U_LAGS, G[hb], marker="o", ms=3, label=f"h = {lab} km")
        ax.set(xlabel="u (h)", ylabel="γ(h, u)", title=f"Semivariogram po vzdialenostiach – {vname}")
        ax.legend(fontsize=8)

        ax = axes[r_, 2]
        lim = np.nanmax(np.abs(diff[1:, :]))
        im = ax.imshow(diff, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        ax.set_yticks(range(len(H_BINS)), [b[2] for b in H_BINS])
        ax.set(xlabel="u (h)", ylabel="h (km)",
               title="Separabilita: ρ(h,u) − ρ(h,0)·ρ(0,u)/ρ(0,0)\n(0 = separabilné, >0 = posun v čase zvyšuje väzbu)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    save_tab(pd.DataFrame(sep_rows), "B7_separabilita")
    save_fig(fig, "B7_semivariogram")


def run() -> None:
    p = _anomaly_panel()
    print("B5 …"); b5_cross_correlation(p)
    print("B6 …"); b6_advection()
    print("B7 …"); b7_semivariogram(p)


if __name__ == "__main__":
    from src.analysis.spatial.common import dump_keys
    run()
    dump_keys()
