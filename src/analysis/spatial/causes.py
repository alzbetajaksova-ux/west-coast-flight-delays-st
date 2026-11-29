"""B9 – príčiny meškania podľa typu počasia a letiska (osoba B).

BTS rozdeľuje minúty meškania letu (iba pri ArrDelay ≥ 15) na CarrierDelay, WeatherDelay, NASDelay,
SecurityDelay a LateAircraftDelay. WeatherDelay zahŕňa iba „extrémne“ počasie; počasie, ktoré len
zníži kapacitu letiska alebo vzdušného priestoru (programy zdržania na zemi, menej príletov za hodinu),
sa zapisuje ako NASDelay a meškanie zdedené od skoršieho letu toho istého lietadla ako LateAircraftDelay.

B9a odlety zo 6 letísk: minúty príčin na odlet podľa počasia na letisku odletu (× letisko);
    nadbytok oproti Jasnu na tom istom letisku, rozložený podľa príčin
B9b prílety na 6 letísk: to isté podľa počasia na letisku príletu (počasie v cieli -> NASDelay)
B9c prečo je priamy podiel počasia iba 1–4 %: širší odhad minút súvisiacich s počasím =
    WeatherDelay + nadbytok NASDelay v hodinách s počasím (odlet alebo cieľ)
    + LateAircraftDelay odletov, ktorých lietadlo priletelo z letiska s počasím (rotácie z B8)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.spatial.common import CATS, NODES, key, path, plt, save_fig, save_tab
from src.analysis.spatial.propagation import _cat_at, _weather_lookup, rotations

CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
CAUSE_SK = {"CarrierDelay": "dopravca", "WeatherDelay": "počasie (priame)", "NASDelay": "NAS (prevádzka)",
            "SecurityDelay": "bezpečnosť", "LateAircraftDelay": "meškajúce lietadlo"}
CAUSE_COL = {"CarrierDelay": "#7f8c8d", "WeatherDelay": "#2471a3", "NASDelay": "#e67e22",
             "SecurityDelay": "#c39bd3", "LateAircraftDelay": "#c0392b"}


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
        shares = pf[CAUSES].div(pf["spolu"], axis=0)
        tab = pf.join(shares.add_prefix("podiel ")).reset_index()
        tab["kategória"] = tab["cat"].astype(int).map(dict(enumerate(CATS)))
        save_tab(tab.drop(columns="cat").rename(columns={side: "letisko"}), f"{name}_priciny_podla_pocasia")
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


def plot(res: dict, broad: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    for ax, (name, title) in zip(axes[:2], [("B9a_odlety", "ODLETY: počasie na letisku odletu"),
                                            ("B9b_prilety", "PRÍLETY: počasie na letisku príletu")]):
        ex = res[name]
        ex = ex[ex["letov"] >= 100].copy()
        lbl = [f"{a} {c.replace('Dážď stredný/silný', 'dážď silný').replace('Dážď slabý', 'dážď slabý')}"
               for a, c in zip(ex["letisko"], ex["kategória"])]
        y = np.arange(len(ex))
        left_pos, left_neg = np.zeros(len(ex)), np.zeros(len(ex))
        for ca in CAUSES:
            v = ex[f"Δ {CAUSE_SK[ca]}"].to_numpy()
            pos = np.where(v > 0, v, 0)
            neg = np.where(v < 0, v, 0)
            ax.barh(y, pos, left=left_pos, color=CAUSE_COL[ca], label=CAUSE_SK[ca])
            ax.barh(y, neg, left=left_neg, color=CAUSE_COL[ca])
            left_pos += pos
            left_neg += neg
        ax.scatter(ex["nadbytok (min/let)"], y, color="black", zorder=3, s=15, label="nadbytok spolu")
        ax.set_yticks(y, lbl, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set(xlabel="nadbytok minút meškania na let oproti Jasnu na tom istom letisku",
               title=f"{title}\n(rozklad nadbytku podľa príčiny, ≥ 100 letov)")
        ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    b = broad.set_index("letisko")
    parts = [("WeatherDelay (priame)", "#2471a3"), ("+ nadbytok NAS pri počasí (odlet/cieľ)", "#e67e22"),
             ("+ nadbytok LateAircraft z lietadiel z počasia", "#c0392b")]
    bottom = np.zeros(len(b))
    for col, c in parts:
        v = 100 * b[col].to_numpy()
        ax.bar(b.index, v, bottom=bottom, color=c, label=col)
        bottom += v
    for i, v in enumerate(bottom):
        ax.text(i, v + 0.2, f"{v:.1f} %", ha="center", fontsize=9)
    ax.set(ylabel="% všetkých minút meškania odletov",
           title="Koľko meškania súvisí s počasím?\npriamy WeatherDelay vs. širší odhad")
    ax.legend(fontsize=8)
    save_fig(fig, "B9_priciny_meskania")


def run() -> None:
    f = _load()
    wl = _weather_lookup()
    print("B9a/b …"); res = b9ab(f, wl)
    print("B9c …"); broad = b9c_broad_share(f, wl)
    plot(res, broad)


if __name__ == "__main__":
    from src.analysis.spatial.common import dump_keys
    run()
    dump_keys()
