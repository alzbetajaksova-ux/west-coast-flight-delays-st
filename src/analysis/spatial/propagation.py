"""B8 – šírenie meškaní po letoch medzi letiskami (osoba B).

Mechanizmus: počasie na letisku X zdrží odlet lietadla z X -> lietadlo prilieta neskoro na j ->
neskoro odlieta z j (LateAircraftDelay), aj keď je na j Jasno.

B8a rotácie lietadiel: prílet lietadla (Tail_Number) na j spárovaný s jeho najbližším ďalším
    odletom z j (plánovaná otočka 20 min – 6 h); koľko z meškania príletu prejde do odletu
B8c prenos počasia cez lietadlá: meškanie nasledujúceho odletu z j, keď prichádzajúce lietadlo
    odlietalo z X s počasím vs. za Jasna v X; iba hodiny, keď je na j Jasno -> matica X -> j,
    porovnanie s adj_flights (Mantel)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.spatial.common import NODES, key, load_adj, mantel, path, plt, save_fig, save_tab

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


def run() -> None:
    f = _flights()
    wl = _weather_lookup()
    r = rotations(f)
    print(f"rotácií: {len(r)}")
    print("B8a …"); b8a_rotations(r)
    print("B8c …"); b8c_weather_transfer(r, wl)


if __name__ == "__main__":
    from src.analysis.spatial.common import dump_keys
    run()
    dump_keys()
