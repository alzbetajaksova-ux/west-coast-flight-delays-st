"""B8 – šírenie meškaní po letoch medzi letiskami (osoba B).

Mechanizmus: počasie na letisku X zdrží odlet lietadla z X -> lietadlo prilieta neskoro na j ->
neskoro odlieta z j (LateAircraftDelay), aj keď je na j Jasno.

B8a rotácie lietadiel: prílet lietadla (Tail_Number) na j spárovaný s jeho najbližším ďalším
    odletom z j (plánovaná otočka 20 min – 6 h); koľko z meškania príletu prejde do odletu
B8b meškanie príletu z X podľa počasia v X (pri odlete z X), lety medzi 6 letiskami
B8c prenos počasia cez lietadlá: meškanie nasledujúceho odletu z j, keď prichádzajúce lietadlo
    odlietalo z X s počasím vs. za Jasna v X; iba hodiny, keď je na j Jasno -> matica X -> j,
    porovnanie s adj_flights (Mantel)
B8d „dovezené počasie“ po hodinách: podiel príletov na j, ktoré odleteli z letiska s aktívnym
    počasím; korelácia s anomáliou meškania na j pri Jasne na j (kandidát na príznak uzla)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.spatial.common import (CATS, CAT_COLORS, NODES, key, load_adj, mantel, path, plt, save_fig,
                                         save_tab, wide)
from src.analysis.spatial.spatial import _anomaly_panel, block_ci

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

    # obrázok: meškanie odletu vs. meškanie príletu podľa rezervy na otočku
    bins = [-60, 0, 15, 30, 60, 120, 300]
    lab = ["≤0", "0–15", "15–30", "30–60", "60–120", "120–300"]
    r = r.assign(in_bin=pd.cut(r["in_ArrDelay"].clip(-60, 300), bins, labels=lab),
                 slack_bin=pd.cut(r["turn_sched_min"], [0, 60, 120, 360], labels=["otočka ≤60 min",
                                                                                   "60–120 min", ">120 min"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    ax = axes[0]
    for sb, g in r.groupby("slack_bin", observed=True):
        m = g.groupby("in_bin", observed=True)["out_DepDelay"].mean()
        ax.plot(m.index.astype(str), m.values, marker="o", label=sb)
    ax.set(xlabel="meškanie príletu lietadla (min)", ylabel="priemerné meškanie nasledujúceho odletu (min)",
           title="Prenos meškania cez otočku lietadla (všetkých 6 letísk)")
    ax.legend()
    ax = axes[1]
    tt = t[t["letisko"] != "spolu"]
    x = np.arange(len(tt))
    ax.bar(x - 0.2, 100 * tt["P(odlet >15 | prílet >15)"], 0.4, label="prílet > 15 min", color="tab:red")
    ax.bar(x + 0.2, 100 * tt["P(odlet >15 | prílet ≤15)"], 0.4, label="prílet ≤ 15 min", color="tab:gray")
    for xi, v in zip(x, tt["podiel LateAircraft v min. odletu"]):
        ax.text(xi, 2, f"LateAircraft\n{100 * v:.0f} %", ha="center", fontsize=8, color="white")
    ax.set_xticks(x, tt["letisko"])
    ax.set(ylabel="% odletov > 15 min", title="Pravdepodobnosť meškajúceho odletu podľa príletu lietadla")
    ax.legend()
    save_fig(fig, "B8a_rotacie")


# ---------------------------------------------------------------------------
# B8b – meškanie príletu z X podľa počasia v X
# ---------------------------------------------------------------------------
def b8b_export(f: pd.DataFrame, wl: pd.Series) -> None:
    g = f[f["Origin"].isin(NODES) & f["Dest"].isin(NODES) & f["dep_utc"].notna() & f["arr_utc"].notna()].copy()
    g["cat_X"] = _cat_at(wl, g["dep_utc"], g["Origin"])
    g["cat_dest"] = _cat_at(wl, g["arr_utc"], g["Dest"])
    g["day"] = g["dep_utc"].dt.date
    rows = []
    for x in NODES:
        gx = g[g["Origin"] == x]
        base = gx[gx["cat_X"] == 0]["ArrDelay"].clip(-60, 300).mean()
        for c, name in enumerate(CATS):
            s = gx[(gx["cat_X"] == c)]
            s2 = s[s["cat_dest"] == 0]
            m, lo, hi = block_ci(s["ArrDelay"].clip(-60, 300).to_numpy(), s["day"].to_numpy())
            rows.append({"odlet z X": x, "počasie v X": name, "letov": len(s), "priem. meškanie príletu": m,
                         "CI dolná": lo, "CI horná": hi, "rozdiel vs. Jasno v X": m - base,
                         "priem. pri Jasne v cieli": s2["ArrDelay"].clip(-60, 300).mean(), "letov (cieľ Jasno)": len(s2)})
    t = save_tab(pd.DataFrame(rows), "B8b_meskanie_priletu_podla_pocasia_v_X")
    key("B8b", {f"{r['odlet z X']}|{r['počasie v X']}": [round(r["priem. meškanie príletu"], 2), int(r["letov"])]
                for _, r in t.iterrows() if r["letov"] >= 30})

    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.16
    for k, name in enumerate(CATS):
        s = t[t["počasie v X"] == name].set_index("odlet z X").reindex(NODES)
        ok = s["letov"] >= 30
        x = np.arange(len(NODES)) + (k - 2) * w
        e = s["priem. meškanie príletu"].where(ok)
        ax.bar(x, e, w, color=CAT_COLORS[name], label=name,
               yerr=[(e - s["CI dolná"]).where(ok).fillna(0), (s["CI horná"] - e).where(ok).fillna(0)], capsize=2)
    ax.set_xticks(range(len(NODES)), NODES)
    ax.set(xlabel="letisko odletu X", ylabel="priemerné meškanie príletu (min, 95 % CI)",
           title="Meškanie príletu letov medzi 6 letiskami podľa počasia na letisku odletu X (≥ 30 letov)")
    ax.legend(fontsize=8, ncol=5)
    save_fig(fig, "B8b_meskanie_priletu_podla_pocasia_v_X")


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
    np.save(path("results") / "tables" / "B" / "B8c_prenos_matica.npy", E)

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


# ---------------------------------------------------------------------------
# B8d – „dovezené počasie“ po hodinách
# ---------------------------------------------------------------------------
def b8d_imported_weather(f: pd.DataFrame, wl: pd.Series, p: pd.DataFrame) -> None:
    g = f[f["Origin"].isin(NODES) & f["Dest"].isin(NODES) & f["dep_utc"].notna() & f["arr_utc"].notna()].copy()
    g["wx_X"] = (_cat_at(wl, g["dep_utc"], g["Origin"]) > 0).astype(float)
    g["hour"] = g["arr_utc"].dt.floor("h")
    imp = g.groupby(["hour", "Dest"])["wx_X"].agg(["mean", "size"]).reset_index()
    ts = pd.read_csv(path("processed") / "timestamps.csv", parse_dates=["time_utc"])
    share = imp.pivot(index="hour", columns="Dest", values="mean").reindex(index=ts["time_utc"], columns=NODES)
    share = share.fillna(0.0).to_numpy()          # bez príletov zo 6 letísk -> 0

    A = np.where(wide(p, "valid").to_numpy(bool), wide(p, "anom").to_numpy(float), np.nan)
    cat = wide(p, "cat").to_numpy()
    sev = wide(p, "severity").to_numpy(float)
    W = load_adj("flights")
    nbr_sev = sev @ (W / W.sum(1, keepdims=True)).T   # počasie susedov vážené letmi (čo „vidí“ GCN s adj_flights)

    rows = []
    for j, ap in enumerate(NODES):
        for k in range(0, 7):
            for name, X in [("dovezené počasie (podiel príletov)", share), ("počasie susedov (adj_flights)", nbr_sev)]:
                x = X[: len(X) - k, j] if k else X[:, j]
                y = A[k:, j]
                c = cat[k:, j] == 0
                ok = np.isfinite(x) & np.isfinite(y) & c
                rows.append({"letisko": ap, "posun h": k, "príznak": name,
                             "r (j Jasno)": np.corrcoef(x[ok], y[ok])[0, 1], "n": int(ok.sum())})
    t = save_tab(pd.DataFrame(rows), "B8d_dovezene_pocasie")
    best = t.loc[t.groupby(["letisko", "príznak"])["r (j Jasno)"].idxmax()]
    key("B8d", {f"{r['letisko']}|{r['príznak']}": [round(r["r (j Jasno)"], 3), int(r["posun h"])]
                for _, r in best.iterrows()})

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, name in zip(axes, ["dovezené počasie (podiel príletov)", "počasie susedov (adj_flights)"]):
        for ap in NODES:
            s = t[(t["letisko"] == ap) & (t["príznak"] == name)]
            ax.plot(s["posun h"], s["r (j Jasno)"], marker="o", label=ap)
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlabel="posun k (h)", ylabel="corr(príznak_j(t), anomália_j(t+k)), j Jasno", title=name)
        ax.legend(fontsize=8, ncol=3)
    save_fig(fig, "B8d_dovezene_pocasie")


def run() -> None:
    f = _flights()
    wl = _weather_lookup()
    r = rotations(f)
    print(f"rotácií: {len(r)}")
    print("B8a …"); b8a_rotations(r)
    print("B8b …"); b8b_export(f, wl)
    print("B8c …"); b8c_weather_transfer(r, wl)
    print("B8d …"); b8d_imported_weather(f, wl, _anomaly_panel())


if __name__ == "__main__":
    from src.analysis.spatial.common import dump_keys
    run()
    dump_keys()
