"""Priestorová a priestorovo-časová analýza (osoba B).

    python -m src.analysis.spatial      # B1–B4, B6–B9 -> results/tables/analyza, results/figures/analyza (~70 s)

B1–B4 účinok počasia po letiskách, mapa, korelácie vs. vzdialenosť, Moranovo I
B6–B7 advekcia počasia, semivariogram a separabilita
B8    šírenie meškania po letoch (rotácie lietadiel), Mantel s adj_flights
B9    príčiny meškania podľa počasia
Dáta berieme z panelu src.analysis.common.panel, aby sa čísla zhodovali s časovou analýzou.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from src.analysis.common import CATS, CAT_COLORS, NODES, panel, plt, seasonal_anomaly
from src.data.config import STATIONS, path
from src.data.graph import load_adj, station_coords


# ========== spoločné pomôcky priestorovej analýzy
# Spoločné pomôcky pre priestorovú analýzu (osoba B).
#
# Dáta berieme z panelu osoby A (src.analysis.temporal.common.panel), aby sa čísla zhodovali
# s kapitolou 1. Výstupy idú do results/figures/analyza a results/tables/analyza.

FIG = path("figures")
TAB = path("tables")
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
    f = TAB / "key_numbers_spatial.json"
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


# ========== B1–B4 priestorové vlastnosti
# B1–B4 – priestorové vlastnosti (osoba B).
#
# B1  účinok počasia podľa letiska: rozdiel anomálie meškania oproti Jasnu na tom istom letisku
#     s blokovým bootstrapom (bloky = dni) a test, či sa účinok medzi letiskami líši (interakcia)
# B2  mapa letísk: meškanie, počasie, letová sieť, regionálne stanice
# B3  korelácie počasia a meškaní medzi dvojicami letísk vs. vzdialenosť; Mantelov test
#     korelačných matíc proti adj_dist / adj_flights / adj_chain (presne cez 720 permutácií)
# B4  Moranovo I na grafe letísk (prednáška 04): I_t pre každú hodinu s presnými permutačnými
#     p-hodnotami a panelové I so spoločným šokom aj bez neho

RNG = np.random.default_rng(42)
REPS = 1000
ADJ_LABEL = {"chain": "reťazec", "dist": "vzdialenosť", "flights": "lety"}


# ---------------------------------------------------------------------------
# pomocné štatistiky
# ---------------------------------------------------------------------------
def _block_boot_means(x: np.ndarray, blocks: np.ndarray, reps: int = REPS) -> np.ndarray:
    """Bootstrap priemeru s prevzorkovaním celých blokov (dní) – rešpektuje autokoreláciu v rámci dňa."""
    df = pd.DataFrame({"x": x, "b": blocks}).dropna()
    g = df.groupby("b")["x"].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    rng = np.random.default_rng(42)   # vlastný generátor -> výsledok nezávisí od poradia volaní
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    return s[idx].sum(1) / n[idx].sum(1)


def block_ci(x, blocks):
    x = np.asarray(x, float)
    if np.isfinite(x).sum() < 3:
        return np.nan, np.nan, np.nan
    b = _block_boot_means(x, blocks)
    return float(np.nanmean(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def _anomaly_panel() -> pd.DataFrame:
    p = panel().copy()
    p["anom"] = seasonal_anomaly(p)
    p["day"] = p["time_local"].dt.date
    return p


# ---------------------------------------------------------------------------
# B1 – účinok počasia podľa letiska
# ---------------------------------------------------------------------------
def b1_effect_by_airport(p: pd.DataFrame) -> pd.DataFrame:
    v = p[p["valid"]]
    rows = []
    for ap in NODES:
        va = v[v["airport"] == ap]
        clear = va[va["cat"] == 0]
        bc = _block_boot_means(clear["anom"].to_numpy(), clear["day"].to_numpy())
        for c, name in enumerate(CATS):
            g = va[va["cat"] == c]
            row = {"letisko": ap, "kategória": name, "hodín": len(g), "priemer y": g["y"].mean(),
                   "anomália": g["anom"].mean()}
            if c > 0 and len(g) >= 10:
                bg = _block_boot_means(g["anom"].to_numpy(), g["day"].to_numpy())
                d = bg - bc
                row.update({"účinok vs. Jasno": g["anom"].mean() - clear["anom"].mean(),
                            "CI dolná": np.quantile(d, 0.025), "CI horná": np.quantile(d, 0.975),
                            "dní": g["day"].nunique()})
            rows.append(row)
    t = save_tab(pd.DataFrame(rows), "B1_ucinok_pocasia_po_letiskach")

    # test heterogenity: líši sa účinok počasia medzi letiskami? (interakcia letisko × kategória)
    import statsmodels.formula.api as smf
    d = v[v["cat"].isin([0, 1, 2, 3])][["anom", "airport", "cat", "day"]].dropna().copy()
    d["cat"] = d["cat"].astype(str)
    m = smf.ols("anom ~ C(airport) * C(cat)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["day"])[0]})
    names = m.model.exog_names
    R = np.array([[1.0 if i == j else 0.0 for j in range(len(names))]
                  for i, nme in enumerate(names) if ":" in nme])
    ft = m.f_test(R)
    het = {"F": float(np.squeeze(ft.fvalue)), "df_num": int(ft.df_num), "df_den": int(ft.df_denom),
           "p": float(ft.pvalue), "pozn": "OLS anomália ~ letisko × kategória (bez snehu), "
                                        "klastrovo robustné chyby po dňoch"}
    key("B1_heterogenita_interakcia", het)

    # obrázok: teplotná mapa účinku + intervaly
    eff = t.pivot(index="letisko", columns="kategória", values="účinok vs. Jasno").reindex(NODES)[CATS[1:]]
    n = t.pivot(index="letisko", columns="kategória", values="hodín").reindex(NODES)[CATS[1:]]
    lo = t.pivot(index="letisko", columns="kategória", values="CI dolná").reindex(NODES)[CATS[1:]]
    hi = t.pivot(index="letisko", columns="kategória", values="CI horná").reindex(NODES)[CATS[1:]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    lim = np.nanmax(np.abs(eff.to_numpy()))
    im = ax.imshow(eff.to_numpy(dtype=float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(eff.columns)), eff.columns, rotation=20)
    ax.set_yticks(range(len(NODES)), NODES)
    ax.grid(False)
    for i in range(len(NODES)):
        for j in range(eff.shape[1]):
            e = eff.iat[i, j]
            if np.isfinite(e):
                sig = "*" if (lo.iat[i, j] > 0 or hi.iat[i, j] < 0) else ""
                ax.text(j, i, f"{e:+.1f}{sig}\nn={int(n.iat[i, j])}", ha="center", va="center", fontsize=8)
            else:
                ax.text(j, i, "—", ha="center", va="center", color="gray")
    fig.colorbar(im, ax=ax, fraction=0.046, label="min oproti Jasnu")
    ax.set_title("Účinok počasia na meškanie podľa letiska\n(* = 95 % CI neobsahuje 0)")

    ax = axes[1]
    w = 0.2
    for k, c in enumerate(["Dážď slabý", "Dážď stredný/silný", "Hmla"]):
        x = np.arange(len(NODES)) + (k - 1) * w
        e, l, h = eff[c].to_numpy(float), lo[c].to_numpy(float), hi[c].to_numpy(float)
        ax.bar(x, e, w, color=CAT_COLORS[c], label=c, yerr=[e - l, h - e], capsize=3,
               error_kw={"lw": 0.8})
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(NODES)), NODES)
    ax.set(ylabel="min oproti Jasnu (95 % CI, blokový bootstrap po dňoch)",
           title=f"Rovnaké počasie, rôzny účinok (test interakcie: F = {het['F']:.1f}, p = {het['p']:.1g})")
    ax.legend()
    save_fig(fig, "B1_ucinok_pocasia_po_letiskach")

    key("B1_ucinok", {f"{r['letisko']}|{r['kategória']}": [round(r["účinok vs. Jasno"], 2),
                                                           round(r["CI dolná"], 2), round(r["CI horná"], 2),
                                                           int(r["hodín"])]
                      for _, r in t.dropna(subset=["účinok vs. Jasno"]).iterrows()})
    return t


# ---------------------------------------------------------------------------
# B2 – mapa letísk
# ---------------------------------------------------------------------------
def b2_map(p: pd.DataFrame) -> None:
    coords = station_coords()
    st = pd.read_csv(path("interim") / "weather_stations_region.csv")
    v = p[p["valid"]]
    stats = pd.DataFrame({
        "odlety": p.groupby("airport")["n_dep"].sum(),
        "priemer y": v.groupby("airport")["y"].mean(),
        "hodín s počasím (%)": 100 * p.groupby("airport")["cat"].apply(lambda s: (s > 0).mean()),
    }).reindex(NODES)
    for c, name in enumerate(CATS[1:], start=1):
        stats[f"{name} (h)"] = p[p["cat"] == c].groupby("airport").size().reindex(NODES).fillna(0).astype(int)
    stats = stats.join(coords[["lat", "lon"]])
    save_tab(stats.reset_index(names="letisko"), "B2_letiska_prehlad")

    A = load_adj("flights")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.scatter(st["LocationLng"], st["LocationLat"], s=6, color="lightgray", label="meteostanice regiónu (E2)")
    for i, j in PAIRS:
        if A[i, j] > 0:
            ax.plot(coords["lon"].iloc[[i, j]], coords["lat"].iloc[[i, j]], color="tab:blue",
                    lw=0.4 + 4 * A[i, j], alpha=0.45, zorder=1)
    sc = ax.scatter(coords["lon"], coords["lat"], s=stats["odlety"] / 600, c=stats["priemer y"],
                    cmap="YlOrRd", vmin=3, vmax=12, edgecolor="black", zorder=3)
    for n, r in coords.iterrows():
        off = (8, -22) if n == "SJC" else (8, -4)
        ax.annotate(f"{n}\n{stats.loc[n, 'priemer y']:.1f} min", (r["lon"], r["lat"]), xytext=off,
                    textcoords="offset points", fontsize=9)
    for g in range(32, 50):
        ax.axhline(g, color="gray", lw=0.2, alpha=0.4)
    for g in range(-125, -115):
        ax.axvline(g, color="gray", lw=0.2, alpha=0.4)
    ax.set(xlim=(-125, -116), ylim=(32, 49), xlabel="zemepisná dĺžka (°)", ylabel="zemepisná šírka (°)",
           title="Letiská: veľkosť = počet odletov, farba = priemerné meškanie,\nhrany = počet letov medzi letiskami")
    ax.set_aspect(1.25)
    ax.grid(False)
    fig.colorbar(sc, ax=ax, fraction=0.04, label="priemerné hodinové meškanie (min)")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    bottom = np.zeros(len(NODES))
    for name in CATS[1:]:
        h = 100 * stats[f"{name} (h)"].to_numpy() / 8760
        ax.bar(NODES, h, bottom=bottom, color=CAT_COLORS[name], label=name)
        bottom += h
    for i, b in enumerate(bottom):
        ax.text(i, b + 0.2, f"{b:.1f} %", ha="center", fontsize=9)
    ax.set(ylabel="% hodín roka 2018", title="Skladba počasia po letiskách (sever → juh)")
    ax.legend()
    save_fig(fig, "B2_mapa_letisk")
    key("B2_prehlad", stats.round(2).to_dict("index"))


# ---------------------------------------------------------------------------
# B3 – korelácie medzi letiskami vs. vzdialenosť
# ---------------------------------------------------------------------------
def _rain_days_2016_2022() -> pd.DataFrame:
    """Indikátor dňa s dažďom (miestny dátum začiatku udalosti) pre 6 letísk, 2016–2022."""
    from src.data.config import STATIONS
    e = pd.read_csv(path("interim") / "weather_events_6.csv", parse_dates=["start"])
    e = e[e["Type"] == "Rain"]
    inv = {v: k for k, v in STATIONS.items()}
    e["airport"] = e["AirportCode"].map(inv)
    e["date"] = e["start"].dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles").dt.date
    days = pd.date_range("2016-01-01", "2022-12-31", freq="D").date
    ind = pd.crosstab(e["date"], e["airport"]).reindex(index=days, columns=NODES, fill_value=0)
    return (ind > 0).astype(float)


def b3_correlation_vs_distance(p: pd.DataFrame) -> None:
    D = distance_km()
    anom = wide(p.assign(anom=np.where(p["valid"], p["anom"], np.nan)), "anom")
    day = wide(p, "day").iloc[:, 0].to_numpy()
    series = {
        "počasie hodinovo 2018 (aktívna udalosť)": wide(p, "cat").gt(0).astype(float),
        "dážď denne 2016–2022": _rain_days_2016_2022(),
        "anomália meškania hodinovo 2018": anom,
        "anomália meškania denne 2018": anom.groupby(day).mean(),
    }
    mats, rows = {}, []
    for name, df in series.items():
        C = df.corr(min_periods=30).to_numpy()
        mats[name] = C
        for i, j in PAIRS:
            rows.append({"premenná": name, "dvojica": f"{NODES[i]}–{NODES[j]}", "vzdialenosť km": D[i, j],
                         "korelácia": C[i, j]})
    t = save_tab(pd.DataFrame(rows), "B3_korelacie_dvojic")

    # Mantelov test: zodpovedá štruktúra korelácií matici susednosti?
    mrows = []
    for name, C in mats.items():
        for a in ADJ_NAMES:
            r, pv = mantel(C, load_adj(a))
            mrows.append({"premenná": name, "matica": f"adj_{a}", "Mantel r": r, "p (720 perm.)": pv})
        r, pv = mantel(C, -D)
        mrows.append({"premenná": name, "matica": "−vzdialenosť", "Mantel r": r, "p (720 perm.)": pv})
    mt = save_tab(pd.DataFrame(mrows), "B3_mantel")
    key("B3_mantel", {f"{r['premenná']}|{r['matica']}": [round(r["Mantel r"], 3), round(r["p (720 perm.)"], 4)]
                      for _, r in mt.iterrows()})
    key("B3_korelacie", {f"{r['premenná']}|{r['dvojica']}": round(r["korelácia"], 3) for _, r in t.iterrows()})

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), gridspec_kw={"height_ratios": [1, 1.05]})
    cols = ["#1f77b4", "#6baed6", "#d62728", "#ff9896"]
    for k, (name, C) in enumerate(mats.items()):
        ax = axes[0, k]
        sub = t[t["premenná"] == name]
        ax.scatter(sub["vzdialenosť km"], sub["korelácia"], color=cols[k], s=40, zorder=3)
        for _, r in sub.iterrows():
            ax.annotate(r["dvojica"], (r["vzdialenosť km"], r["korelácia"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
        x, y = sub["vzdialenosť km"].to_numpy(), sub["korelácia"].to_numpy()
        b = np.polyfit(x, y, 1)
        xx = np.linspace(0, x.max(), 50)
        ax.plot(xx, np.polyval(b, xx), color="gray", ls="--", lw=1)
        md = mt[(mt["premenná"] == name) & (mt["matica"] == "−vzdialenosť")].iloc[0]
        ax.set(title=f"{name}\nMantel r (−vzdial.) = {md['Mantel r']:.2f}, p = {md['p (720 perm.)']:.3f}",
               xlabel="vzdialenosť (km)", ylabel="korelácia")
        ax.axhline(0, color="black", lw=0.6)

        ax = axes[1, k]
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(6), NODES, fontsize=8)
        ax.set_yticks(range(6), NODES, fontsize=8)
        ax.grid(False)
        for i in range(6):
            for j in range(6):
                if i != j:
                    ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.012, label="Pearsonova korelácia")
    fig.suptitle("Korelácia medzi letiskami klesá so vzdialenosťou – pri počasí výrazne, pri meškaní slabšie",
                 fontsize=13, fontweight="bold")
    try:
        fig.savefig(FIG / "B3_korelacie_vs_vzdialenost.png")
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# B4 – Moranovo I
# ---------------------------------------------------------------------------
def moran_hourly(X: np.ndarray, W: np.ndarray, chunk: int = 1000):
    """Globálne Moranovo I pre každý riadok X [T, n] s riadkovo štandardizovanou W (S0 = n,
    takže I_t = Σ w_ij z_i z_j / Σ z_i²). Riadky s NaN alebo bez variability -> NaN.
    p-hodnota (jednostranná, I > 0) presne cez všetkých n! permutácií hodnôt medzi uzlami."""
    W = row_standardize(W)
    z = X - X.mean(1, keepdims=True)
    den = (z ** 2).sum(1)
    ok = np.isfinite(den) & (den > 1e-12)
    I = np.full(len(X), np.nan)
    pv = np.full(len(X), np.nan)
    zi = z[ok]
    I[ok] = np.einsum("ti,ij,tj->t", zi, W, zi) / den[ok]
    out = np.empty(len(zi))
    for s in range(0, len(zi), chunk):
        zp = zi[s:s + chunk][:, PERMS]                                   # [t, 720, n]
        Ip = np.einsum("tpi,ij,tpj->tp", zp, W, zp) / den[ok][s:s + chunk, None]
        out[s:s + chunk] = (Ip >= I[ok][s:s + chunk, None] - 1e-12).mean(1)
    pv[ok] = out
    return I, pv


def min_p_hourly(X: np.ndarray) -> np.ndarray:
    """Najmenšia dosiahnuteľná permutačná p-hodnota v každej hodine = 1 / počet rôznych
    rozmiestnení hodnôt (pri zhodných hodnotách, napr. 0/1, je permutácií menej ako 720)."""
    from math import factorial
    out = np.full(len(X), np.nan)
    for t, row in enumerate(X):
        if np.isfinite(row).all():
            _, c = np.unique(row, return_counts=True)
            out[t] = np.prod([factorial(k) for k in c]) / factorial(len(row))
    return out


def moran_panel(X: np.ndarray, W: np.ndarray, remove_common: bool) -> tuple[float, float]:
    """Panelové (priestorovo-časové) Moranovo I: každé letisko sa štandardizuje v čase,
    I = Σ_t z_t' W z_t / Σ_t z_t' z_t  (= vážený priemer korelácií susedov pri riadkovo
    štandardizovanej W). Nulová hypotéza: permutácia označení uzlov (presne 720).
    remove_common=True najprv odpočíta priemer cez letiská v každej hodine (spoločný šok)."""
    X = X[np.isfinite(X).all(1)]
    if remove_common:
        X = X - X.mean(1, keepdims=True)
    Z = (X - X.mean(0)) / X.std(0)
    W = row_standardize(W)
    den = (Z ** 2).sum()
    I0 = np.einsum("ti,ij,tj->", Z, W, Z) / den
    S = Z.T @ Z                                                          # [n, n]
    Ip = np.array([(W * S[np.ix_(q, q)]).sum() / den for q in PERMS])
    return float(I0), float((Ip >= I0 - 1e-12).mean())


def b4_moran(p: pd.DataFrame) -> None:
    n = len(NODES)
    EI = -1 / (n - 1)
    valid = wide(p, "valid").to_numpy(bool)
    allv = valid.all(1)
    day = wide(p, "day").iloc[:, 0].to_numpy()
    cat = wide(p, "cat").to_numpy()

    variables = {
        "meškanie y": np.where(allv[:, None], wide(p, "y").to_numpy(float), np.nan),
        "anomália meškania": np.where(allv[:, None], wide(p, "anom").to_numpy(float), np.nan),
        "počasie aktívne (0/1)": (cat > 0).astype(float),
        "závažnosť počasia": wide(p, "severity").to_numpy(float),
    }

    rows = []
    for vname, X in variables.items():
        minp = min_p_hourly(X)
        for a in ADJ_NAMES:
            W = load_adj(a)
            I, pv = moran_hourly(X, W)
            m, lo, hi = block_ci(I, day)
            ok = np.isfinite(I)
            rows.append({"premenná": vname, "matica": f"adj_{a}", "hodín": int(ok.sum()), "priemer I_t": m,
                         "CI dolná": lo, "CI horná": hi, "E[I]": EI,
                         "podiel hodín I_t > E[I]": float((I[ok] > EI).mean()),
                         "podiel hodín p<0,05 (I>0)": float((pv[ok] < 0.05).mean()),
                         "podiel hodín, kde p<0,05 je dosiahnuteľné": float((minp[ok] < 0.05).mean()),
                         "medián I_t": float(np.nanmedian(I))})
    t = save_tab(pd.DataFrame(rows), "B4_moran_globalne")
    key("B4_moran", {f"{r['premenná']}|{r['matica']}": [round(r["priemer I_t"], 3), round(r["CI dolná"], 3),
                                                          round(r["CI horná"], 3),
                                                          round(r["podiel hodín p<0,05 (I>0)"], 3), r["hodín"]]
                     for _, r in t.iterrows()})

    # panelové Moranovo I (časové rady letísk; so spoločným šokom aj bez neho)
    prow = []
    for vname in ["anomália meškania", "počasie aktívne (0/1)", "závažnosť počasia"]:
        X = variables[vname]
        if vname != "anomália meškania":
            X = np.where(allv[:, None], X, np.nan)  # rovnaké hodiny ako pri meškaní
        for rc in [False, True]:
            for a in ADJ_NAMES:
                I, pv = moran_panel(X, load_adj(a), remove_common=rc)
                prow.append({"premenná": vname, "spoločný šok odstránený": rc, "matica": f"adj_{a}",
                             "I panel": I, "p (720 perm.)": pv})
    pt = save_tab(pd.DataFrame(prow), "B4_moran_panel")
    key("B4_moran_panel", {f"{r['premenná']}|{'bez spol.' if r['spoločný šok odstránený'] else 's spol.'}|"
                           f"{r['matica']}": [round(r["I panel"], 3), round(r["p (720 perm.)"], 4)]
                           for _, r in pt.iterrows()})
    cs = wide(p, "anom").to_numpy(float)[allv]
    common_share = float(np.var(cs.mean(1)) * len(NODES) / np.var(cs, axis=0).sum())
    key("B4_podiel_spolocneho_soku", round(common_share, 3))


def run_b1_b4() -> None:
    p = _anomaly_panel()
    print("B1 …"); b1_effect_by_airport(p)
    print("B2 …"); b2_map(p)
    print("B3 …"); b3_correlation_vs_distance(p)
    print("B4 …"); b4_moran(p)


# ========== B6–B7 advekcia, semivariogram
# B6–B7 – priestorovo-časové závislosti (osoba B).
#
# B6  advekcia: hodinové krížové korelácie zrážok 2016–2022 medzi letiskami (k = −48..48 h),
#     posun maxima (kladný = sever predbieha juh), odhad rýchlosti, stabilita po rokoch
# B7  empirický priestorovo-časový semivariogram γ(h, u) (prednáška 06) pre štandardizovanú
#     anomáliu meškania a závažnosť počasia; separabilita ρ(h, u) vs. ρ(h, 0)·ρ(0, u)

RNG_B7 = np.random.default_rng(7)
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
    rows, yrs = [], []
    for a, b in ADV_PAIRS:
        x, y = P[a].to_numpy(), P[b].to_numpy()
        r = np.array([_corr_lag(x, y, k)[0] for k in lags])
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
    t = pd.DataFrame(rows)
    ty = save_tab(pd.DataFrame(yrs), "B6_advekcia_po_rokoch")
    agg = ty.groupby(["sever", "juh"]).agg(rokov_kladna_asymetria=("asymetria", lambda s: int((s > 0).sum())),
                                           posun_min=("posun maxima h", "min"),
                                           posun_max=("posun maxima h", "max")).reset_index()
    t = t.merge(agg, on=["sever", "juh"])
    save_tab(t, "B6_advekcia")

    key("B6_advekcia", {f"{r['sever']}->{r['juh']}": {"posun h": int(r["posun maxima h"]),
                                                      "asymetria": round(r["asymetria"], 3),
                                                      "rýchlosť km/h": None if pd.isna(r["rýchlosť km/h"])
                                                      else round(r["rýchlosť km/h"], 1),
                                                      "rokov s kladnou asymetriou (z 7)":
                                                          int(r["rokov_kladna_asymetria"])}
                        for _, r in t.iterrows()})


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
        idx = RNG_B7.integers(0, nb, nb)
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

    save_tab(pd.DataFrame(sep_rows), "B7_separabilita")


def run_b6_b7() -> None:
    p = _anomaly_panel()
    print("B6 …"); b6_advection()
    print("B7 …"); b7_semivariogram(p)


# ========== B8 šírenie meškania po letoch
# B8 – šírenie meškaní po letoch medzi letiskami (osoba B).
#
# Mechanizmus: počasie na letisku X zdrží odlet lietadla z X -> lietadlo prilieta neskoro na j ->
# neskoro odlieta z j (LateAircraftDelay), aj keď je na j Jasno.
#
# B8a rotácie lietadiel: prílet lietadla (Tail_Number) na j spárovaný s jeho najbližším ďalším
#     odletom z j (plánovaná otočka 20 min – 6 h); koľko z meškania príletu prejde do odletu
# B8c prenos počasia cez lietadlá: meškanie nasledujúceho odletu z j, keď prichádzajúce lietadlo
#     odlietalo z X s počasím vs. za Jasna v X; iba hodiny, keď je na j Jasno -> matica X -> j,
#     porovnanie s adj_flights (Mantel)

MIN_TURN, MAX_TURN = pd.Timedelta(minutes=20), pd.Timedelta(hours=6)
BUFFER_MIN = 30      # predpokladaný minimálny čas na otočku pri výpočte rezervy (slack)


# ---------------------------------------------------------------------------
# dáta
# ---------------------------------------------------------------------------
def _flights() -> pd.DataFrame:
    f = pd.read_parquet(path("interim") / "flights_clean.parquet",
                        columns=["FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "Dest", "DepDelay",
                                 "ArrDelay", "Cancelled", "Diverted", "dep_utc", "arr_utc", "CarrierDelay",
                                 "WeatherDelay", "NASDelay", "LateAircraftDelay"])
    f = f[(f["Cancelled"] == 0) & (f["Diverted"] == 0) & f["Tail_Number"].notna()]
    return f


def _weather_lookup() -> pd.Series:
    """(hodina UTC, letisko) -> kategória počasia (0 Jasno ... 4 Sneh)."""
    w = pd.read_csv(path("interim") / "weather_hourly.csv", parse_dates=["time_utc"],
                    usecols=["time_utc", "airport", "weather_cat"])
    return w.set_index(["time_utc", "airport"])["weather_cat"]


def _cat_at(wl: pd.Series, times: pd.Series, airports: pd.Series) -> np.ndarray:
    idx = pd.MultiIndex.from_arrays([times.dt.floor("h"), airports])
    return wl.reindex(idx).to_numpy()


def rotations(f: pd.DataFrame) -> pd.DataFrame:
    """Prílet na j (Dest v NODES) + najbližší nasledujúci odlet toho istého lietadla z j."""
    inb = f[f["Dest"].isin(NODES) & f["arr_utc"].notna()].copy()
    out = f[f["Origin"].isin(NODES) & f["dep_utc"].notna()].copy()
    inb = inb.rename(columns=lambda c: f"in_{c}").rename(columns={"in_Tail_Number": "tail", "in_Dest": "j"})
    out = out.rename(columns=lambda c: f"out_{c}").rename(columns={"out_Tail_Number": "tail", "out_Origin": "j"})
    inb = inb.sort_values("in_arr_utc")
    out = out.sort_values("out_dep_utc")
    r = pd.merge_asof(inb, out, left_on="in_arr_utc", right_on="out_dep_utc", by=["tail", "j"],
                      direction="forward", allow_exact_matches=False, tolerance=MAX_TURN)
    r = r[r["out_dep_utc"].notna()]
    r["turn_sched_min"] = (r["out_dep_utc"] - r["in_arr_utc"]).dt.total_seconds() / 60
    r = r[r["turn_sched_min"] >= MIN_TURN.total_seconds() / 60]
    # každý odlet iba raz (najbližší predchádzajúci prílet)
    r = r.sort_values("in_arr_utc").drop_duplicates(["tail", "out_dep_utc"], keep="last")
    r["slack_min"] = r["turn_sched_min"] - BUFFER_MIN
    r["propag_min"] = np.maximum(0, r["in_ArrDelay"] - r["slack_min"])
    return r.reset_index(drop=True)


# ---------------------------------------------------------------------------
# B8a – rotácie
# ---------------------------------------------------------------------------
def b8a_rotations(r: pd.DataFrame) -> None:
    rows = []
    for j in NODES + ["spolu"]:
        g = r if j == "spolu" else r[r["j"] == j]
        late_in = g["in_ArrDelay"] > 15
        b = np.polyfit(g["propag_min"].clip(upper=300), g["out_DepDelay"].clip(upper=300), 1)
        rows.append({"letisko": j, "rotácií": len(g), "medián plán. otočky (min)": g["turn_sched_min"].median(),
                     "P(odlet >15 | prílet >15)": (g.loc[late_in, "out_DepDelay"] > 15).mean(),
                     "P(odlet >15 | prílet ≤15)": (g.loc[~late_in, "out_DepDelay"] > 15).mean(),
                     "corr(prílet, odlet)": g["in_ArrDelay"].clip(-60, 300).corr(g["out_DepDelay"].clip(-60, 300)),
                     "sklon odlet ~ prenesené": b[0],
                     "podiel LateAircraft v min. odletu": g["out_LateAircraftDelay"].sum() /
                         g[["out_CarrierDelay", "out_WeatherDelay", "out_NASDelay",
                            "out_LateAircraftDelay"]].sum().sum()})
    t = save_tab(pd.DataFrame(rows), "B8a_rotacie")
    key("B8a_rotacie", t.set_index("letisko").round(3).to_dict("index"))


# ---------------------------------------------------------------------------
# B8c – prenos počasia cez lietadlá (matica X -> j)
# ---------------------------------------------------------------------------
def b8c_weather_transfer(r: pd.DataFrame, wl: pd.Series) -> None:
    g = r[r["in_Origin"].isin(NODES) & r["in_dep_utc"].notna()].copy()
    g["cat_X"] = _cat_at(wl, g["in_dep_utc"], g["in_Origin"])
    g["cat_j"] = _cat_at(wl, g["out_dep_utc"], g["j"])
    g = g[g["cat_j"] == 0]                       # na j je pri odlete Jasno
    g["wx_X"] = g["cat_X"] > 0
    g["day"] = g["out_dep_utc"].dt.date
    y = g["out_DepDelay"].clip(-60, 300)
    rows = []
    E = np.full((len(NODES), len(NODES)), np.nan)
    for a, x in enumerate(NODES):
        for b, j in enumerate(NODES):
            s = g[(g["in_Origin"] == x) & (g["j"] == j)]
            if len(s) < 50 or s["wx_X"].sum() < 20:
                continue
            ys = y.loc[s.index]
            w1, w0 = s["wx_X"].to_numpy(), ~s["wx_X"].to_numpy()
            d = ys[w1].mean() - ys[w0].mean()
            # bootstrap po dňoch: rozdiel priemerov
            days = s["day"].to_numpy()
            ud = np.unique(days)
            rng = np.random.default_rng(a * 10 + b)
            df = pd.DataFrame({"y": ys.to_numpy(), "w": w1, "d": days})
            agg = df.groupby(["d", "w"])["y"].agg(["sum", "size"]).unstack(fill_value=0)
            S1, N1 = agg[("sum", True)].to_numpy(), agg[("size", True)].to_numpy()
            S0, N0 = agg[("sum", False)].to_numpy(), agg[("size", False)].to_numpy()
            bs = []
            for _ in range(500):
                ii = rng.integers(0, len(ud), len(ud))
                if N1[ii].sum() and N0[ii].sum():
                    bs.append(S1[ii].sum() / N1[ii].sum() - S0[ii].sum() / N0[ii].sum())
            E[a, b] = d
            rows.append({"počasie v X": x, "odlet z j": j, "rotácií": len(s), "s počasím v X": int(w1.sum()),
                         "meškanie odletu (počasie v X)": ys[w1].mean(), "meškanie odletu (Jasno v X)": ys[w0].mean(),
                         "rozdiel": d, "CI dolná": np.quantile(bs, 0.025), "CI horná": np.quantile(bs, 0.975),
                         "meškanie príletu (počasie v X)": s.loc[w1, "in_ArrDelay"].mean(),
                         "meškanie príletu (Jasno v X)": s.loc[w0, "in_ArrDelay"].mean()})
    t = save_tab(pd.DataFrame(rows), "B8c_prenos_pocasia_cez_lietadla")
    np.save(TAB / "B8c_prenos_matica.npy", E)

    E0 = np.nan_to_num(E)
    Es = (E0 + E0.T) / 2
    mrows = []
    for a_ in ["chain", "dist", "flights"]:
        rr, pv = mantel(Es, load_adj(a_))
        mrows.append({"matica": f"adj_{a_}", "Mantel r": rr, "p (720 perm.)": pv})
    mt = save_tab(pd.DataFrame(mrows), "B8c_prenos_mantel")
    key("B8c_prenos", {f"{r['počasie v X']}->{r['odlet z j']}": [round(r["rozdiel"], 2), round(r["CI dolná"], 2),
                                                               round(r["CI horná"], 2), int(r["s počasím v X"])]
                       for _, r in t.iterrows()})
    key("B8c_mantel", {r["matica"]: [round(r["Mantel r"], 3), round(r["p (720 perm.)"], 4)] for _, r in mt.iterrows()})

    sig = np.zeros_like(E, bool)
    for _, r in t.iterrows():
        sig[NODES.index(r["počasie v X"]), NODES.index(r["odlet z j"])] = r["CI dolná"] > 0
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    lim = np.nanmax(np.abs(E))
    im = ax.imshow(E, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.grid(False)
    ax.set_xticks(range(6), NODES); ax.set_yticks(range(6), NODES)
    for a in range(6):
        for b in range(6):
            if np.isfinite(E[a, b]):
                ax.text(b, a, f"{E[a, b]:+.1f}{'*' if sig[a, b] else ''}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="min")
    m = mt.set_index("matica")
    ax.set(xlabel="nasledujúci odlet z letiska j (na j Jasno)", ylabel="počasie v X pri odlete lietadla na j",
           title=f"Prenos počasia cez lietadlá: Δ meškania odletu z j\n"
                 f"(* = 95 % CI > 0; Mantel s adj_flights r = {m.loc['adj_flights', 'Mantel r']:.2f}, "
                 f"adj_dist r = {m.loc['adj_dist', 'Mantel r']:.2f})")
    ax = axes[1]
    tt = t.sort_values("rozdiel", ascending=False).head(12)
    lbl = [f"{a}→{b}" for a, b in zip(tt["počasie v X"], tt["odlet z j"])]
    ax.barh(lbl[::-1], tt["rozdiel"][::-1], xerr=[(tt["rozdiel"] - tt["CI dolná"])[::-1],
                                                  (tt["CI horná"] - tt["rozdiel"])[::-1]],
            color="tab:red", capsize=3)
    for i, (_, r_) in enumerate(tt[::-1].iterrows()):
        ax.text(0.3, i, f"n={int(r_['s počasím v X'])}", va="center", fontsize=8, color="white")
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Δ meškania nasledujúceho odletu z j (min, 95 % CI)",
           title="12 najsilnejších dvojíc X → j")
    save_fig(fig, "B8c_prenos_pocasia_cez_lietadla")


def run_b8() -> None:
    f = _flights()
    wl = _weather_lookup()
    r = rotations(f)
    print(f"rotácií: {len(r)}")
    print("B8a …"); b8a_rotations(r)
    print("B8c …"); b8c_weather_transfer(r, wl)


# ========== B9 príčiny meškania
# B9 – príčiny meškania podľa typu počasia a letiska (osoba B).
#
# BTS rozdeľuje minúty meškania letu (iba pri ArrDelay ≥ 15) na CarrierDelay, WeatherDelay, NASDelay,
# SecurityDelay a LateAircraftDelay. WeatherDelay zahŕňa iba „extrémne“ počasie; počasie, ktoré len
# zníži kapacitu letiska alebo vzdušného priestoru (programy zdržania na zemi, menej príletov za hodinu),
# sa zapisuje ako NASDelay a meškanie zdedené od skoršieho letu toho istého lietadla ako LateAircraftDelay.
#
# B9a odlety zo 6 letísk: minúty príčin na odlet podľa počasia na letisku odletu (× letisko);
#     nadbytok oproti Jasnu na tom istom letisku, rozložený podľa príčin
# B9b prílety na 6 letísk: to isté podľa počasia na letisku príletu (počasie v cieli -> NASDelay)
# B9c prečo je priamy podiel počasia iba 1–4 %: širší odhad minút súvisiacich s počasím =
#     WeatherDelay + nadbytok NASDelay v hodinách s počasím (odlet alebo cieľ)
#     + LateAircraftDelay odletov, ktorých lietadlo priletelo z letiska s počasím (rotácie z B8)

CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
CAUSE_SK = {"CarrierDelay": "dopravca", "WeatherDelay": "počasie (priame)", "NASDelay": "NAS (prevádzka)",
            "SecurityDelay": "bezpečnosť", "LateAircraftDelay": "meškajúce lietadlo"}


def _load() -> pd.DataFrame:
    f = pd.read_parquet(path("interim") / "flights_clean.parquet",
                        columns=["Tail_Number", "Origin", "Dest", "DepDelay", "ArrDelay", "Cancelled", "Diverted",
                                 "dep_utc", "arr_utc", *CAUSES])
    f = f[(f["Cancelled"] == 0) & (f["Diverted"] == 0)].copy()
    f[CAUSES] = f[CAUSES].fillna(0.0)       # príčiny sú vyplnené iba pri ArrDelay ≥ 15, inak 0 minút
    return f


def _per_flight(g: pd.DataFrame, side: str) -> pd.DataFrame:
    """Priemer minút každej príčiny na let podľa (letisko, kategória počasia)."""
    out = g.groupby([side, "cat"])[CAUSES].mean()
    out["letov"] = g.groupby([side, "cat"]).size()
    out["spolu"] = out[CAUSES].sum(axis=1)
    return out


def _excess(pf: pd.DataFrame, side: str) -> pd.DataFrame:
    rows = []
    for ap in NODES:
        if (ap, 0) not in pf.index:
            continue
        base = pf.loc[(ap, 0)]
        for c in range(1, len(CATS)):
            if (ap, c) not in pf.index or pf.loc[(ap, c), "letov"] < 30:
                continue
            r = pf.loc[(ap, c)]
            row = {"letisko": ap, "kategória": CATS[c], "letov": int(r["letov"]),
                   "spolu (min/let)": r["spolu"], "Jasno (min/let)": base["spolu"],
                   "nadbytok (min/let)": r["spolu"] - base["spolu"]}
            for ca in CAUSES:
                row[f"Δ {CAUSE_SK[ca]}"] = r[ca] - base[ca]
            rows.append(row)
    return pd.DataFrame(rows)


def b9ab(f: pd.DataFrame, wl: pd.Series) -> dict:
    res = {}
    dep = f[f["Origin"].isin(NODES) & f["dep_utc"].notna()].copy()
    dep["cat"] = _cat_at(wl, dep["dep_utc"], dep["Origin"])
    arr = f[f["Dest"].isin(NODES) & f["arr_utc"].notna()].copy()
    arr["cat"] = _cat_at(wl, arr["arr_utc"], arr["Dest"])
    for name, g, side in [("B9a_odlety", dep, "Origin"), ("B9b_prilety", arr, "Dest")]:
        g = g[g["cat"].notna()]
        pf = _per_flight(g, side)
        ex = save_tab(_excess(pf, side), f"{name}_nadbytok_podla_priciny")
        res[name] = ex
        key(name, {f"{r['letisko']}|{r['kategória']}": {"nadbytok": round(r["nadbytok (min/let)"], 2),
                                                         **{c: round(r[f"Δ {CAUSE_SK[c]}"], 2)
                                                            for c in ["WeatherDelay", "NASDelay",
                                                                      "LateAircraftDelay", "CarrierDelay"]}}
                    for _, r in ex.iterrows()})
    return res


def b9c_broad_share(f: pd.DataFrame, wl: pd.Series) -> pd.DataFrame:
    dep = f[f["Origin"].isin(NODES) & f["dep_utc"].notna()].copy()
    dep["cat_o"] = _cat_at(wl, dep["dep_utc"], dep["Origin"])
    dep["cat_d"] = np.nan
    m = dep["Dest"].isin(NODES) & dep["arr_utc"].notna()
    dep.loc[m, "cat_d"] = _cat_at(wl, dep.loc[m, "arr_utc"], dep.loc[m, "Dest"])
    dep["wx_od"] = (dep["cat_o"] > 0) | (dep["cat_d"] > 0)

    # LateAircraft zdedené od lietadla, ktoré priletelo z letiska s počasím (iba prílety zo 6 letísk)
    r = rotations(f[f["Tail_Number"].notna()])
    r = r[r["in_Origin"].isin(NODES) & r["in_dep_utc"].notna()].copy()
    r["wx_in"] = _cat_at(wl, r["in_dep_utc"], r["in_Origin"]) > 0
    wx_out = r.loc[r["wx_in"], ["tail", "out_dep_utc"]].assign(late_wx=True)
    dep = dep.merge(wx_out, left_on=["Tail_Number", "dep_utc"], right_on=["tail", "out_dep_utc"], how="left")
    dep["late_wx"] = dep["late_wx"].fillna(False).astype(bool)

    rows = []
    for ap in NODES + ["spolu"]:
        g = dep if ap == "spolu" else dep[dep["Origin"] == ap]
        tot = g[CAUSES].sum().sum()
        wd = g["WeatherDelay"].sum()
        # nadbytok NAS: NAS minúty v hodinách s počasím mínus to, čo by mali pri miere NAS za Jasna
        clear = g[~g["wx_od"]]
        nas_rate = clear["NASDelay"].mean()
        gw = g[g["wx_od"]]
        nas_ex = max(0.0, gw["NASDelay"].sum() - nas_rate * len(gw))
        # LateAircraft od lietadiel z počasia: nad mieru LateAircraft pri ostatných odletoch
        la_rate = g.loc[~g["late_wx"], "LateAircraftDelay"].mean()
        gl = g[g["late_wx"]]
        la_ex = max(0.0, gl["LateAircraftDelay"].sum() - la_rate * len(gl))
        rows.append({"letisko": ap, "minút spolu": tot, "WeatherDelay (priame)": wd / tot,
                     "+ nadbytok NAS pri počasí (odlet/cieľ)": nas_ex / tot,
                     "+ nadbytok LateAircraft z lietadiel z počasia": la_ex / tot,
                     "širší odhad spolu": (wd + nas_ex + la_ex) / tot,
                     "podiel odletov s počasím (odlet/cieľ)": g["wx_od"].mean(),
                     "podiel odletov s lietadlom z počasia": g["late_wx"].mean()})
    t = save_tab(pd.DataFrame(rows), "B9c_siroky_podiel_pocasia")
    key("B9c", t.set_index("letisko").round(4).to_dict("index"))
    return t


def run_b9() -> None:
    f = _load()
    wl = _weather_lookup()
    print("B9a/b …"); b9ab(f, wl)
    print("B9c …"); b9c_broad_share(f, wl)


def main() -> None:
    run_b1_b4()   # účinok počasia po letiskách, mapa, korelácie vs. vzdialenosť, Moranovo I
    run_b6_b7()   # advekcia, semivariogram
    run_b8()      # šírenie meškaní po letoch
    run_b9()      # príčiny meškania
    dump_keys()


if __name__ == "__main__":
    main()
