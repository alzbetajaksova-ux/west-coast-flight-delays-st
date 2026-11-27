"""B1–B4 – priestorové vlastnosti (osoba B).

B1  účinok počasia podľa letiska: rozdiel anomálie meškania oproti Jasnu na tom istom letisku
    s blokovým bootstrapom (bloky = dni) a test, či sa účinok medzi letiskami líši (interakcia)
B2  mapa letísk: meškanie, počasie, letová sieť, regionálne stanice
B3  korelácie počasia a meškaní medzi dvojicami letísk vs. vzdialenosť; Mantelov test
    korelačných matíc proti adj_dist / adj_flights / adj_chain (presne cez 720 permutácií)
B4  Moranovo I na grafe letísk (prednáška 04): I_t pre každú hodinu, presné permutačné
    p-hodnoty, priemer s blokovým bootstrapom, lokálne I_i, rozdiel pri počasí a bez neho
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.spatial.common import (ADJ_NAMES, AP_COLORS, CATS, CAT_COLORS, NODES, PAIRS, PERMS, distance_km,
                                         key, load_adj, mantel, panel, path, plt, row_standardize, save_fig,
                                         save_tab, seasonal_anomaly, station_coords, wide)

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
        fig.savefig(path("results") / "figures" / "B" / "B3_korelacie_vs_vzdialenost.png")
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


def local_moran(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Lokálne Moranovo I_i = z_i / m2 · (Wz)_i, m2 = (1/n) Σ z_i² (prednáška 04) pre každý riadok [T, n]."""
    W = row_standardize(W)
    z = X - X.mean(1, keepdims=True)
    m2 = (z ** 2).mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m2 > 1e-12, z / m2 * (z @ W.T), np.nan)


QUADRANTS = ["high–high", "low–low", "high–low", "low–high"]


def local_min_p(W: np.ndarray) -> np.ndarray:
    """Najmenšie dosiahnuteľné obojstranné p lokálneho testu pre každý uzol pri spojitých dátach:
    extrémnu hodnotu (Wz)_i dáva k = Π (počet susedov s rovnakou váhou)! permutácií, p_min = 2k / 5!."""
    from math import factorial
    W = row_standardize(W)
    n = len(W)
    out = []
    for i in range(n):
        w = np.round(np.delete(W[i], i), 10)
        _, c = np.unique(w, return_counts=True)
        out.append(min(1.0, 2 * np.prod([factorial(k) for k in c]) / factorial(n - 1)))
    return np.array(out)


def local_moran_test(X: np.ndarray, W: np.ndarray):
    """Lokálne Moranovo I_i s lokálnym (podmieneným) permutačným testom.

    Pre uzol i ostáva z_i na mieste a hodnoty ostatných 5 uzlov sa permutujú (presne 5! = 120).
    m2 sa pri permutácii nemení, takže stačí porovnať (Wz)_i. p je obojstranné:
    2 · min(podiel ≥ pozorované, podiel ≤ pozorované). Kvadrant podľa znamienok z_i a (Wz)_i.
    Vracia I [T, n], p [T, n], kvadrant [T, n] (0 HH, 1 LL, 2 HL, 3 LH, −1 neplatné)."""
    import itertools
    W = row_standardize(W)
    T, n = X.shape
    z = X - X.mean(1, keepdims=True)
    m2 = (z ** 2).mean(1)
    ok = np.isfinite(m2) & (m2 > 1e-12)
    lag = z @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        I = np.where(ok[:, None], z / m2[:, None] * lag, np.nan)
    P = np.array(list(itertools.permutations(range(n - 1))))           # [120, 5]
    pv = np.full((T, n), np.nan)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        zo = z[ok][:, others][:, P]                                      # [t, 120, 5]
        lp = zo @ W[i, others]                                           # [t, 120]
        obs = lag[ok, i][:, None]
        up = (lp >= obs - 1e-12).mean(1)
        lo = (lp <= obs + 1e-12).mean(1)
        # pri z_i = 0 je I_i = 0 bez ohľadu na susedov -> p = 1
        pi = np.minimum(1.0, 2 * np.minimum(up, lo))
        pi[np.abs(z[ok, i]) < 1e-12] = 1.0
        pv[ok, i] = pi
    q = np.full((T, n), -1)
    hi_z, hi_l = z > 0, lag > 0
    q[hi_z & hi_l] = 0
    q[~hi_z & ~hi_l] = 1
    q[hi_z & ~hi_l] = 2
    q[~hi_z & hi_l] = 3
    q[~ok] = -1
    return I, pv, q


def b4_moran(p: pd.DataFrame) -> None:
    n = len(NODES)
    EI = -1 / (n - 1)
    valid = wide(p, "valid").to_numpy(bool)
    allv = valid.all(1)
    day = wide(p, "day").iloc[:, 0].to_numpy()
    month = wide(p, "month").iloc[:, 0].to_numpy()
    cat = wide(p, "cat").to_numpy()
    any_weather = (cat > 0).any(1)

    variables = {
        "meškanie y": np.where(allv[:, None], wide(p, "y").to_numpy(float), np.nan),
        "anomália meškania": np.where(allv[:, None], wide(p, "anom").to_numpy(float), np.nan),
        "počasie aktívne (0/1)": (cat > 0).astype(float),
        "závažnosť počasia": wide(p, "severity").to_numpy(float),
    }

    rows, per_hour = [], {}
    for vname, X in variables.items():
        minp = min_p_hourly(X)
        for a in ADJ_NAMES:
            W = load_adj(a)
            I, pv = moran_hourly(X, W)
            per_hour[(vname, a)] = (I, pv)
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

    # Moranovo I priemerných hodnôt (statický obraz: sú susedné letiská celkovo podobné?)
    srows = []
    for vname, X in variables.items():
        xm = np.nanmean(X, axis=0)[None, :]
        for a in ADJ_NAMES:
            I, pv = moran_hourly(xm, load_adj(a))
            srows.append({"premenná (ročný priemer)": vname, "matica": f"adj_{a}", "I": I[0], "p (720 perm.)": pv[0]})
    save_tab(pd.DataFrame(srows), "B4_moran_rocne_priemery")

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

    # anomália meškania: hodiny s počasím vs. bez počasia, po mesiacoch
    crow = []
    for a in ADJ_NAMES:
        I, _ = per_hour[("anomália meškania", a)]
        for label, sel in [("niekde počasie", any_weather), ("všade Jasno", ~any_weather)]:
            m, lo, hi = block_ci(np.where(sel, I, np.nan), day)
            crow.append({"matica": f"adj_{a}", "podmienka": label, "hodín": int((sel & np.isfinite(I)).sum()),
                         "priemer I_t": m, "CI dolná": lo, "CI horná": hi})
    ct = save_tab(pd.DataFrame(crow), "B4_moran_podla_pocasia")
    key("B4_moran_podla_pocasia", {f"{r['matica']}|{r['podmienka']}": [round(r["priemer I_t"], 3),
                                                                       round(r["CI dolná"], 3),
                                                                       round(r["CI horná"], 3)]
                                    for _, r in ct.iterrows()})
    mon = pd.DataFrame({f"adj_{a}": pd.Series(per_hour[("anomália meškania", a)][0]).groupby(month).mean()
                        for a in ADJ_NAMES})
    save_tab(mon.reset_index(names="mesiac"), "B4_moran_po_mesiacoch")

    # lokálne Moranovo I_i s lokálnym permutačným testom a kvadrantmi (prednáška 04)
    lrows, lisa = [], {}
    for vname in ["anomália meškania", "závažnosť počasia"]:
        for a in ["dist", "flights"]:
            L, pl, q = local_moran_test(variables[vname], load_adj(a))
            lisa[(vname, a)] = (L, pl, q)
            pmin = local_min_p(load_adj(a))
            for i, ap in enumerate(NODES):
                ok = q[:, i] >= 0
                sig = ok & (pl[:, i] < 0.05)
                m, lo, hi = block_ci(L[:, i], day)
                row = {"premenná": vname, "matica": f"adj_{a}", "letisko": ap, "hodín": int(ok.sum()),
                       "priemer I_i": m, "CI dolná": lo, "CI horná": hi,
                       "min. dosiahnuteľné p": float(pmin[i]),
                       "významných (p<0,05)": float(sig.sum() / ok.sum())}
                for k, qn in enumerate(QUADRANTS):
                    row[f"{qn} význ."] = float((sig & (q[:, i] == k)).sum() / ok.sum())
                    row[f"{qn} všetky"] = float(((q[:, i] == k) & ok).sum() / ok.sum())
                lrows.append(row)
    lt = save_tab(pd.DataFrame(lrows), "B4_moran_lokalne")
    key("B4_lisa", {f"{r['premenná']}|{r['matica']}|{r['letisko']}":
                    {"význ.": round(r["významných (p<0,05)"], 3),
                     **{qn: round(r[f"{qn} význ."], 3) for qn in QUADRANTS}} for _, r in lt.iterrows()})

    # počasie (závažnosť) v SFO/SJC/LAX: kvadrant v hodinách, keď je na letisku aktívne počasie
    wrows = []
    L, pl, q = lisa[("závažnosť počasia", "dist")]
    for i, ap in enumerate(NODES):
        act = (cat[:, i] > 0) & (q[:, i] >= 0)
        if act.sum():
            wrows.append({"letisko": ap, "hodín s počasím": int(act.sum()),
                          **{f"{qn}": float((q[act, i] == k).mean()) for k, qn in enumerate(QUADRANTS)},
                          "významných": float((pl[act, i] < 0.05).mean())})
    save_tab(pd.DataFrame(wrows), "B4_lisa_pocasie_aktivne")

    # obrázok
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes[0, 0]
    w = 0.26
    for k, a in enumerate(ADJ_NAMES):
        s = t[t["matica"] == f"adj_{a}"]
        x = np.arange(len(s)) + (k - 1) * w
        ax.bar(x, s["priemer I_t"], w, label=f"adj_{a} ({ADJ_LABEL[a]})",
               yerr=[s["priemer I_t"] - s["CI dolná"], s["CI horná"] - s["priemer I_t"]], capsize=3)
    ax.axhline(EI, color="black", ls="--", lw=1, label="E[I] = −1/(n−1) = −0,2")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(len(variables)), list(variables), rotation=10)
    ax.set(ylabel="priemerné I_t (95 % CI, bootstrap po dňoch)", title="Globálne Moranovo I po hodinách")
    ax.legend(fontsize=8)

    qcol = {"high–high": "#c0392b", "low–low": "#2e86c1", "high–low": "#f5b041", "low–high": "#85c1e9"}

    def _stack(ax, x, shares: dict, width, hatch=None, label=True):
        bottom = np.zeros(len(x))
        for qn in QUADRANTS:
            h = 100 * np.asarray(shares[qn], float)
            ax.bar(x, h, width, bottom=bottom, color=qcol[qn], edgecolor="white", hatch=hatch,
                   label=qn if label else None)
            bottom += h
        return bottom

    # horný panel: kvadrant letiska v hodinách, keď je na ňom aktívne počasie (závažnosť, adj_dist)
    ax = axes[0, 1]
    wt = pd.DataFrame(wrows).set_index("letisko").reindex(NODES)
    _stack(ax, np.arange(len(NODES)), {qn: wt[qn] for qn in QUADRANTS}, 0.6)
    for i, ap in enumerate(NODES):
        ax.text(i, 101, f"n={int(wt.loc[ap, 'hodín s počasím'])}", ha="center", fontsize=8)
    ax.set_xticks(range(len(NODES)), NODES)
    ax.set(ylabel="% hodín s počasím na letisku", ylim=(0, 108),
           title="Lokálne Moranovo I_i – závažnosť počasia (adj_dist), hodiny s počasím na letisku\n"
                 "high–high = počasie aj u susedov, high–low = počasie iba lokálne")
    ax.legend(fontsize=8, loc="lower right")

    # dolný panel: anomália meškania, všetky platné hodiny, adj_dist vs. adj_flights
    ax = axes[1, 1]
    s = lt[lt["premenná"] == "anomália meškania"]
    for k, a in enumerate(["dist", "flights"]):
        ss = s[s["matica"] == f"adj_{a}"].set_index("letisko").reindex(NODES)
        x = np.arange(len(NODES)) + (k - 0.5) * 0.4
        top = _stack(ax, x, {qn: ss[f"{qn} všetky"] for qn in QUADRANTS}, 0.38,
                     hatch=None if k == 0 else "//", label=k == 0)
        for xi, b, sg, pm in zip(x, top, ss["významných (p<0,05)"], ss["min. dosiahnuteľné p"]):
            txt = f"význ. {100 * sg:.1f} %" if pm < 0.05 else f"p_min = {pm:.1f}"
            ax.text(xi, b + 1, txt, ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(range(len(NODES)), NODES)
    ax.legend(*ax.get_legend_handles_labels(), fontsize=8, loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, -0.06))
    ax.set(ylabel="% platných hodín", ylim=(0, 125),
           title="Lokálne Moranovo I_i – anomália meškania (plné = adj_dist, šrafované = adj_flights)\n"
                 "význ. = podiel hodín s p<0,05 (lokálny permutačný test, 120 perm.)")
    ax.set_xticks(range(len(NODES)), NODES)
    ax.tick_params(axis="x", pad=2)

    ax = axes[1, 0]
    groups = [(v, rc) for v in ["anomália meškania", "počasie aktívne (0/1)"] for rc in [False, True]]
    for k, a in enumerate(ADJ_NAMES):
        vals, ps = [], []
        for v, rc in groups:
            r = pt[(pt["premenná"] == v) & (pt["spoločný šok odstránený"] == rc) & (pt["matica"] == f"adj_{a}")].iloc[0]
            vals.append(r["I panel"]); ps.append(r["p (720 perm.)"])
        x = np.arange(len(groups)) + (k - 1) * 0.26
        ax.bar(x, vals, 0.26, label=f"adj_{a}")
        for xi, vi, pi in zip(x, vals, ps):
            ax.text(xi, vi + (0.01 if vi >= 0 else -0.03), f"p={pi:.3f}", ha="center", fontsize=7, rotation=90,
                    va="bottom" if vi >= 0 else "top")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(len(groups)), [f"{v}\n{'bez spoločného šoku' if rc else 's spoločným šokom'}"
                                       for v, rc in groups], fontsize=8)
    ax.set(ylabel="panelové I", ylim=(-0.4, 0.42),
           title="Panelové Moranovo I (časové rady, p z 720 permutácií uzlov)")
    ax.legend(fontsize=8)

    save_fig(fig, "B4_moran")


def run() -> None:
    p = _anomaly_panel()
    print("B1 …"); b1_effect_by_airport(p)
    print("B2 …"); b2_map(p)
    print("B3 …"); b3_correlation_vs_distance(p)
    print("B4 …"); b4_moran(p)


if __name__ == "__main__":
    from src.analysis.spatial.common import dump_keys
    run()
    dump_keys()
