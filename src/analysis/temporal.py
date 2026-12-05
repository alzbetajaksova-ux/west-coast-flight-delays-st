"""Časová analýza (osoba A): obsah dát, časové vlastnosti, vplyv počasia v čase, kontroly.

    python -m src.analysis.temporal     # A1–A4 -> results/tables/analyza, results/figures/analyza (~20 s)

A1 obsah dát, rozdelenie DepDelay, príčiny meškania, cieľová premenná, udalosti počasia
A2 denný/týždenný/ročný profil, ACF/PACF, stacionarita (ADF, KPSS)
A3 meškanie podľa kategórie počasia, event study, oneskorená korelácia
A4 kontroly spojenia letisko–stanica a letného času, typickosť roka 2018, kategórie v rozdeleniach
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.analysis.common import (AP_COLORS, CATS, CAT_COLORS, DOW_SK, MONTHS_SK, NODES, departures, dump_keys,
                                 flights, key, mean_ci, panel, plt, save_fig, save_tab, seasonal_anomaly)
from src.data.config import STATIONS, load_config, path


# ========== A1 obsah dát
# A1 – Obsah a charakteristiky dát: rozsah, rozdelenie DepDelay, príčiny meškania, hodinový cieľ,
# počet hodín podľa kategórie počasia a trvanie udalostí.

CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
CAUSE_SK = {"CarrierDelay": "dopravca", "WeatherDelay": "počasie", "NASDelay": "NAS (letová prevádzka)",
            "SecurityDelay": "bezpečnosť", "LateAircraftDelay": "meškajúce lietadlo"}


def overview() -> None:
    wrep = json.loads((path("interim") / "weather_report.json").read_text(encoding="utf-8"))
    frep = json.loads((path("interim") / "flights_dst_report.json").read_text(encoding="utf-8"))
    f, d = flights(), departures()
    w6 = pd.read_csv(path("interim") / "weather_events_6.csv", parse_dates=["start", "end"])
    rows = [
        ("Počasie – udalosti v USA 2016–2022", 8_627_181),
        ("Počasie – stanice v regióne mriežky", wrep["region_stations"]),
        ("Počasie – udalosti v regióne mriežky", wrep["region_events_total"]),
        ("Počasie – udalosti na 6 letiskách 2016–2022", len(w6)),
        ("Počasie – udalosti na 6 letiskách 2018", int((w6["start"].dt.year == 2018).sum())),
        ("Lety 2018 – všetky (USA)", 7_206_195),
        ("Lety – štart alebo cieľ na 6 letiskách", frep["n_rows_touching_6"]),
        ("Lety – odlety zo 6 letísk", len(d)),
        ("Lety – priamo medzi 6 letiskami", int((f["Origin"].isin(NODES) & f["Dest"].isin(NODES)).sum())),
        ("Lety – prílety na 6 letísk", int(f["Dest"].isin(NODES).sum())),
        ("Odlety – zrušené", int(d["Cancelled"].sum())),
        ("Odlety – odklonené", int(d["Diverted"].sum())),
        ("Odlety mimo osi 2018 v UTC (31. 12. večer miestne)", frep["departures_outside_utc_year"]),
        ("Hodiny na osi (UTC)", 8760),
    ]
    save_tab(pd.DataFrame(rows, columns=["položka", "počet"]), "A1_prehlad_dat")
    key("n_departures", len(d))
    key("n_flights_touching", frep["n_rows_touching_6"])


def depdelay_distribution() -> None:
    d = departures()
    x = d["DepDelay"].dropna()
    q = x.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999])
    summ = {
        "n": len(x), "priemer": x.mean(), "smer. odchýlka": x.std(), "medián": x.median(),
        "šikmosť": stats.skew(x), "špicatosť (excess)": stats.kurtosis(x),
        "min": x.min(), "max": x.max(),
        "podiel < 0 (skôr)": (x < 0).mean(), "podiel > 15 min": (x > 15).mean(),
        "podiel > 60 min": (x > 60).mean(), "podiel > 180 min": (x > 180).mean(),
        "podiel > 360 min (orezané)": (x > 360).mean(),
        "podiel minút z letov > 60 min": x[x > 60].sum() / x[x > 0].sum(),
    }
    summ.update({f"kvantil {k:g}": v for k, v in q.items()})
    save_tab(pd.Series(summ).rename("hodnota").rename_axis("štatistika").reset_index(), "A1_depdelay_statistiky")
    for k_, v in [("dep_mean", x.mean()), ("dep_median", x.median()), ("dep_p99", q[0.99]), ("dep_skew", stats.skew(x)),
                  ("dep_kurt", stats.kurtosis(x)), ("dep_share_neg", (x < 0).mean()), ("dep_share_gt15", (x > 15).mean()),
                  ("dep_share_gt60", (x > 60).mean()), ("dep_minutes_share_from_gt60", summ["podiel minút z letov > 60 min"]),
                  ("dep_max", x.max())]:
        key(k_, float(v))

    by_ap = d.groupby("Origin")["DepDelay"].agg(
        n="count", priemer="mean", medián="median", p90=lambda s: s.quantile(.9), p99=lambda s: s.quantile(.99),
        šikmosť=lambda s: stats.skew(s.dropna())).reindex(NODES)
    by_ap["podiel > 15 min"] = d.groupby("Origin")["DepDel15"].mean().reindex(NODES)
    by_ap["zrušené"] = d.groupby("Origin")["Cancelled"].mean().reindex(NODES)
    save_tab(by_ap.reset_index().rename(columns={"Origin": "letisko"}), "A1_depdelay_po_letiskach")


def delay_causes() -> None:
    d = departures()
    s = d.groupby("Origin")[CAUSES].sum().reindex(NODES)
    share = s.div(s.sum(1), axis=0)
    out = share.rename(columns=CAUSE_SK)
    out["minúty spolu"] = s.sum(1)
    save_tab(out.reset_index().rename(columns={"Origin": "letisko"}), "A1_priciny_meskania")
    tot = s.sum() / s.sum().sum()
    for c in CAUSES:
        key(f"cause_share_{c}", float(tot[c]))
    key("weather_delay_share_by_airport", share["WeatherDelay"].round(4).to_dict())


def hourly_target() -> None:
    p = panel()
    v = p[p["valid"]]
    key("valid_share", float(p["valid"].mean()))
    key("valid_hours_by_airport", p.groupby("airport")["valid"].sum().reindex(NODES).astype(int).to_dict())
    key("y_hourly_mean", float(v["y"].mean()))
    key("y_hourly_median", float(v["y"].median()))
    key("y_hourly_std", float(v["y"].std()))
    key("y_hourly_skew", float(stats.skew(v["y"])))
    key("n_dep_per_valid_hour_median", float(v["n_dep"].median()))
    night = p[p["hour_local"].between(1, 4)]
    key("night_departures_1_459", int(night["n_dep"].sum()))
    tab = p.groupby("airport").agg(platné_hodiny=("valid", "sum"), podiel_platných=("valid", "mean"),
                                   odletov_za_hodinu_medián=("n_dep", lambda s: s[s >= 3].median()),
                                   y_priemer=("y", "mean"), y_medián=("y", "median"), y_std=("y", "std")).reindex(NODES)
    save_tab(tab.reset_index(), "A1_hodinovy_ciel")


def weather_events() -> None:
    w6 = pd.read_csv(path("interim") / "weather_events_6.csv", parse_dates=["start", "end"])
    w6["dur_h"] = (w6["end"] - w6["start"]).dt.total_seconds() / 3600
    w6["airport"] = w6["AirportCode"].str[1:]
    w6["year"] = w6["start"].dt.year
    dur = w6.groupby("Type")["dur_h"].describe(percentiles=[.5, .9])[["count", "mean", "50%", "90%", "max"]]
    save_tab(dur.reset_index(), "A1_trvanie_udalosti")
    key("event_duration_median_h", float(w6["dur_h"].median()))
    key("event_duration_p90_h", float(w6["dur_h"].quantile(.9)))
    p = panel()
    hc = pd.crosstab(p["airport"], p["cat_name"]).reindex(NODES)[CATS]
    hcv = pd.crosstab(p.loc[p["valid"], "airport"], p.loc[p["valid"], "cat_name"]).reindex(NODES)[CATS]
    save_tab(hc.join(hcv.add_suffix(" (platné)")).reset_index(), "A1_hodiny_kategorii_2018")


def run_a1() -> None:
    overview()
    depdelay_distribution()
    delay_causes()
    hourly_target()
    weather_events()


# ========== A2 časové vlastnosti
# A2 – Časové vlastnosti: denný, týždenný a ročný profil meškania a počasia, ACF/PACF, stacionarita.

def profiles() -> None:
    """Obrázok A2_profily: denný, týždenný a ročný profil meškania a počasia."""
    d = departures()
    p = panel()
    # --- denný profil (miestna hodina) ---
    dh = d.groupby(["hour_local", "Origin"])["DepDelay"].mean().unstack()[NODES]
    cnt = d.groupby(["hour_local", "Origin"]).size().unstack()[NODES]
    dh = dh.where(cnt >= 300)            # nočné hodiny s pár letmi skresľujú
    wx = p.groupby(["hour_local", "cat_name"]).size().unstack().fillna(0)
    wx = wx.div(wx.sum(1), axis=0)[CATS[1:]] * 100
    allh = d.groupby("hour_local")["DepDelay"].mean()
    allh = allh[d.groupby("hour_local").size() >= 1000]
    key("daily_profile_min_hour", int(allh.idxmin()))
    key("daily_profile_min", float(allh.min()))
    key("daily_profile_max_hour", int(allh.idxmax()))
    key("daily_profile_max", float(allh.max()))

    # --- týždenný profil ---
    dw = d.groupby(["dow", "Origin"])["DepDelay"].mean().unstack()[NODES]
    w_all = d.groupby("dow")["DepDelay"].mean()
    key("weekly_profile", w_all.round(2).rename(index=dict(enumerate(DOW_SK))).to_dict())

    # --- ročný profil (mesiace) ---
    dm = d.groupby(["month", "Origin"])["DepDelay"].mean().unstack()[NODES]
    dm["všetky"] = d.groupby("month")["DepDelay"].mean()
    key("monthly_mean_all", dm["všetky"].round(2).rename(index=dict(enumerate(MONTHS_SK, 1))).to_dict())
    wm = p.groupby(["month", "cat_name"]).size().unstack().fillna(0)[CATS[1:]]

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    ax = axes[0, 0]
    for n in NODES:
        ax.plot(dh.index, dh[n], color=AP_COLORS[n], label=n, marker=".")
    ax.set(title="Denný profil DepDelay", xlabel="miestna hodina odletu", ylabel="min", xticks=range(0, 24, 3))
    ax.legend(ncol=2)
    ax = axes[0, 1]
    for n in NODES:
        ax.plot(dw.index, dw[n], color=AP_COLORS[n], label=n, marker="o")
    ax.set(title="Týždenný profil DepDelay", ylabel="min", xticks=range(7))
    ax.set_xticklabels(DOW_SK)
    ax = axes[0, 2]
    for n in NODES:
        ax.plot(dm.index, dm[n], color=AP_COLORS[n], label=n, marker="o")
    ax.plot(dm.index, dm["všetky"], color="k", lw=2.5, label="všetky")
    ax.set(title="Ročný profil DepDelay (2018)", ylabel="min", xticks=range(1, 13))
    ax.set_xticklabels(MONTHS_SK, rotation=45)
    ax.legend(ncol=2)
    ax = axes[1, 0]
    ax.stackplot(wx.index, *[wx[c] for c in wx.columns], colors=[CAT_COLORS[c] for c in wx.columns], labels=wx.columns)
    ax.set(title="Denný profil počasia (podiel hodín)", xlabel="miestna hodina", ylabel="% hodín", xticks=range(0, 24, 3))
    ax.legend(loc="upper right")
    ax = axes[1, 1]
    cn = d.groupby(["hour_local", "Origin"]).size().unstack()[NODES] / 365
    for n in NODES:
        ax.plot(cn.index, cn[n], color=AP_COLORS[n], label=n)
    ax.set(title="Počet odletov za hodinu (priemerný deň)", xlabel="miestna hodina", ylabel="odletov / h", xticks=range(0, 24, 3))
    ax = axes[1, 2]
    bottom = np.zeros(12)
    for c in CATS[1:]:
        ax.bar(wm.index, wm[c], bottom=bottom, color=CAT_COLORS[c], label=c)
        bottom += wm[c].to_numpy()
    ax.set(title="Hodiny s počasím po mesiacoch (6 letísk, 2018)", ylabel="letisko-hodiny", xticks=range(1, 13))
    ax.set_xticklabels(MONTHS_SK, rotation=45)
    ax.legend()
    save_fig(fig, "A2_profily")


def acf_analysis() -> None:
    """ACF/PACF hodinového meškania a anomálie, ADF a KPSS dennej rady -> A2_acf_stacionarita."""
    p = panel()
    rows = []
    for n in NODES:
        sub = p[p["airport"] == n]
        a = acf(sub["y"].to_numpy(), nlags=24, missing="conservative")
        # PACF potrebuje súvislú radu: neplatné hodiny nahradíme sezónnym priemerom (hodina × deň)
        prof = sub.groupby(["hour_local", "dow_local"])["y"].transform("mean")
        pa = pacf(sub["y"].fillna(prof.fillna(sub["y"].mean())).to_numpy(), nlags=2, method="ywm")
        # anomália (bez denného/týždenného profilu) – koľko pamäte zostane po odstránení sezónnosti
        an = acf((sub["y"] - prof).to_numpy(), nlags=6, missing="conservative")
        dser = sub.groupby(sub["time_local"].dt.date)["y"].mean().dropna()
        adf = adfuller(dser, autolag="AIC")
        kp = kpss(dser, regression="c", nlags="auto")
        rows.append({"letisko": n, "ADF stat": adf[0], "ADF p": adf[1], "KPSS stat": kp[0], "KPSS p": kp[1],
                     "ACF lag 1 h": a[1], "ACF lag 24 h": a[24], "ACF anomálie lag 1 h": an[1],
                     "ACF anomálie lag 6 h": an[6], "PACF lag 1 h": pa[1], "PACF lag 2 h": pa[2]})
    t = save_tab(pd.DataFrame(rows), "A2_acf_stacionarita")
    for col, name in [("ACF lag 1 h", "acf_lag1_mean"), ("ACF lag 24 h", "acf_lag24_mean"),
                      ("ACF anomálie lag 1 h", "anom_acf_lag1_mean"), ("ACF anomálie lag 6 h", "anom_acf_lag6_mean"),
                      ("PACF lag 1 h", "pacf_lag1_mean"), ("PACF lag 2 h", "pacf_lag2_mean")]:
        key(name, float(t[col].mean()))
    key("adf_p_max", float(t["ADF p"].max()))
    key("kpss_p_min", float(t["KPSS p"].min()))


def run_a2() -> None:
    profiles()
    acf_analysis()


# ========== A3 vplyv počasia v čase
# A3 – Vplyv počasia v čase: meškanie podľa kategórie a letiska,
# event study (nábeh a doznievanie meškania okolo udalosti) a korelácia s posunom.

def by_category() -> None:
    p = panel()
    v = p[p["valid"]].copy()
    v["anom"] = seasonal_anomaly(p)[p["valid"]]
    rows = []
    for c in CATS:
        g = v[v["cat_name"] == c]
        m, lo, hi = mean_ci(g["y"].to_numpy())
        am, alo, ahi = mean_ci(g["anom"].to_numpy())
        rows.append({"kategória": c, "hodín": len(g), "priemer y": m, "95% CI dolná": lo, "95% CI horná": hi,
                     "medián y": g["y"].median(), "anomália (min)": am, "anom CI dolná": alo, "anom CI horná": ahi,
                     "podiel > 15 min (hod.)": g["dep_del15_share"].mean(), "zrušené": g["cancel_share"].mean()})
    cat = save_tab(pd.DataFrame(rows), "A3_meskanie_podla_kategorie")
    key("delay_by_category", cat.set_index("kategória")[["hodín", "priemer y", "medián y", "anomália (min)"]].round(2).to_dict("index"))

    t = v.pivot_table(index="airport", columns="cat_name", values="y", aggfunc="mean").reindex(NODES)[CATS]
    n = v.pivot_table(index="airport", columns="cat_name", values="y", aggfunc="size").reindex(NODES)[CATS]
    save_tab(t.round(2).join(n.add_suffix(" n")).reset_index(), "A3_kategoria_x_letisko")
    key("rain_heavy_sfo_vs_clear", [float(t.loc["SFO", "Dážď stredný/silný"]), float(t.loc["SFO", "Jasno"])])
    key("fog_sea_vs_clear", [float(t.loc["SEA", "Hmla"]), float(t.loc["SEA", "Jasno"])])
    key("fog_lax_vs_clear", [float(t.loc["LAX", "Hmla"]), float(t.loc["LAX", "Jasno"])])
    key("rain_any_sfo_vs_clear", [float(v.loc[(v.airport == "SFO") & v.cat.isin([1, 2]), "y"].mean()),
                                  float(t.loc["SFO", "Jasno"])])


def _episodes(active: np.ndarray, cat: np.ndarray, merge_gap: int = 1):
    """Súvislé epizódy aktívneho počasia (medzery <= merge_gap h sa spoja): (start, end, max_cat)."""
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []
    eps, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap + 1:
            eps.append((s, prev))
            s = i
        prev = i
    eps.append((s, prev))
    return [(a, b, int(cat[a:b + 1].max())) for a, b in eps]


def event_study(pre: int = 6, post: int = 12) -> None:
    p = panel().copy()
    p["anom"] = seasonal_anomaly(p)
    rows = []
    for n in NODES:
        sub = p[p["airport"] == n].reset_index(drop=True)
        cat = sub["cat"].to_numpy()
        anom = sub["anom"].to_numpy()
        eps = _episodes(cat > 0, cat)
        for k, (a, b, mc) in enumerate(eps):
            nxt = eps[k + 1][0] if k + 1 < len(eps) else len(sub) + 999
            prv = eps[k - 1][1] if k > 0 else -999
            for rel in range(-pre, post + 1):
                # zarovnanie na koniec epizódy; po konci iba čisté hodiny (bez ďalšej udalosti)
                t = b + rel
                if 0 <= t < len(sub) and (rel <= 0 or t < nxt) and t > prv:
                    rows.append({"airport": n, "cat": mc, "dur": b - a + 1, "align": "koniec", "rel": rel, "anom": anom[t]})
                t = a + rel
                if 0 <= t < len(sub) and (rel >= 0 or t > prv) and t <= b + post and t < nxt:
                    rows.append({"airport": n, "cat": mc, "dur": b - a + 1, "align": "začiatok", "rel": rel, "anom": anom[t]})
    es = pd.DataFrame(rows).dropna(subset=["anom"])
    es["cat_name"] = es["cat"].map(dict(enumerate(CATS)))
    out = []
    for (al, c, r), g in es.groupby(["align", "cat_name", "rel"]):
        m, lo, hi = mean_ci(g["anom"].to_numpy(), reps=300)
        out.append({"zarovnanie": al, "kategória": c, "posun_h": r, "n": len(g), "anomália": m, "CI dolná": lo, "CI horná": hi})
    tab = save_tab(pd.DataFrame(out), "A3_event_study")

    # doznievanie: prvá hodina po konci, keď 95 % CI obsahuje 0 (a ostane tak 2 h)
    decay = {}
    for c in CATS[1:]:
        g = tab[(tab["zarovnanie"] == "koniec") & (tab["kategória"] == c) & (tab["posun_h"] >= 0)].sort_values("posun_h")
        ok = ((g["CI dolná"] <= 0) & (g["CI horná"] >= 0)).to_numpy()
        h = next((int(g["posun_h"].iloc[i]) for i in range(len(ok) - 1) if ok[i] and ok[i + 1]), None)
        decay[c] = {"anomália pri konci": float(g["anomália"].iloc[0]) if len(g) else None,
                    "hodín do odznenia": h, "epizód": int(es[(es["cat_name"] == c) & (es["align"] == "koniec") & (es["rel"] == 0)].shape[0])}
    key("event_decay", decay)
    n_eps = es[(es["align"] == "koniec") & (es["rel"] == 0)].groupby("cat_name").size()
    key("n_episodes_valid_end", n_eps.to_dict())

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
    for ax, al in zip(axes, ["začiatok", "koniec"]):
        for c in CATS[1:]:
            g = tab[(tab["zarovnanie"] == al) & (tab["kategória"] == c)].sort_values("posun_h")
            if g["n"].median() < 15:
                continue
            ax.plot(g["posun_h"], g["anomália"], color=CAT_COLORS[c], marker="o", ms=3, label=f"{c}")
            ax.fill_between(g["posun_h"], g["CI dolná"], g["CI horná"], color=CAT_COLORS[c], alpha=0.15)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", ls=":", lw=1)
        ax.set(title=f"Anomália meškania okolo {al.replace('začiatok', 'začiatku').replace('koniec', 'konca')} epizódy počasia",
               xlabel=f"hodiny od {al.replace('začiatok', 'začiatku').replace('koniec', 'konca')}", ylabel="min (95 % CI)")
    axes[1].legend()
    save_fig(fig, "A3_event_study")


def lagged_corr(max_lag: int = 12) -> None:
    p = panel().copy()
    p["anom"] = seasonal_anomaly(p)
    rows = []
    for n in NODES:
        sub = p[p["airport"] == n].reset_index(drop=True)
        w = (sub["cat"] > 0).astype(float)
        r = [w.corr(sub["anom"].shift(-k)) for k in range(-6, max_lag + 1)]
        rows.append(pd.Series(r, index=range(-6, max_lag + 1), name=n))
    df = pd.DataFrame(rows).T.rename_axis("posun_h").reset_index()
    save_tab(df, "A3_korelacia_s_posunom")
    key("lagcorr_k0", {n: round(float(df.loc[df.posun_h == 0, n].iloc[0]), 3) for n in NODES})
    key("lagcorr_k3", {n: round(float(df.loc[df.posun_h == 3, n].iloc[0]), 3) for n in NODES})


def run_a3() -> None:
    by_category()
    event_study()
    lagged_corr()


# ========== A4 kontroly spojenia, typickosť roka
# A4 – Kontroly spojenia: Origin ↔ stanica, CRSDepTime „2400“, letný čas 11. 3. a 4. 11. 2018,
# typickosť roka 2018 a tabuľka kategórií počasia v rozdeleniach.

def _haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def join_checks() -> None:
    ap = pd.read_csv(path("airports")).set_index("iata_code")
    st = pd.read_csv(path("interim") / "weather_stations_region.csv").set_index("AirportCode")
    rows = []
    for n in NODES:
        s = STATIONS[n]
        rows.append({"letisko": n, "stanica": s, "lat letisko": ap.loc[n, "latitude"], "lon letisko": ap.loc[n, "longitude"],
                     "lat stanica": st.loc[s, "LocationLat"], "lon stanica": st.loc[s, "LocationLng"],
                     "vzdialenosť (km)": _haversine(ap.loc[n, "latitude"], ap.loc[n, "longitude"],
                                                    st.loc[s, "LocationLat"], st.loc[s, "LocationLng"]),
                     "časové pásmo stanice": st.loc[s, "TimeZone"],
                     "bunka mriežky (riadok, stĺpec)": f"({st.loc[s, 'grid_row']}, {st.loc[s, 'grid_col']})"})
    df = save_tab(pd.DataFrame(rows), "A4_letisko_stanica")
    key("max_station_distance_km", float(df["vzdialenosť (km)"].max()))
    cells = {n: [int(st.loc[STATIONS[n], "grid_row"]), int(st.loc[STATIONS[n], "grid_col"])] for n in NODES}
    key("grid_cells_unique", len({tuple(v) for v in cells.values()}) == len(NODES))

    rep = json.loads((path("interim") / "flights_dst_report.json").read_text(encoding="utf-8"))
    checks = pd.DataFrame([
        ("CRSDepTime = '2400'", rep["crs_dep_2400"]),
        ("CRSArrTime = '2400'", rep["crs_arr_2400"]),
        ("odlety v neexistujúcej hodine 11. 3. 02:00–02:59", rep["departures_dst"]["nonexistent_spring_forward"]),
        ("odlety v dvojznačnej hodine 4. 11. 01:00–01:59", rep["departures_dst"]["ambiguous_fall_back"]),
        ("prílety v dvojznačnej hodine 4. 11.", rep["arrivals_dst"]["ambiguous_fall_back"]),
        ("prílety s dátumom +1 deň (cez polnoc)", rep["arrival_date_shift_counts"].get("1", 0)),
        ("odlety mimo osi 2018 UTC", rep["departures_outside_utc_year"]),
        ("zrušené lety s vyplneným DepDelay", rep["cancelled_with_depdelay"]),
        ("DepDelay orezané na 360 min", rep["depdelay_clipped_high"]),
        ("max. vzdialenosť letisko–stanica (km)", round(float(df["vzdialenosť (km)"].max()), 2)),
    ], columns=["kontrola", "hodnota"])
    save_tab(checks, "A4_kontroly_spojenia")
    key("dst_ambiguous_departures", rep["departures_dst"]["ambiguous_fall_back"])
    key("clipped_360", rep["depdelay_clipped_high"])


def typical_year() -> None:
    w6 = pd.read_csv(path("interim") / "weather_events_6.csv", parse_dates=["start", "end"])
    w6["airport"] = w6["AirportCode"].str[1:]
    w6["year"], w6["month"] = w6["start"].dt.year, w6["start"].dt.month
    w6["hours"] = (w6["end"] - w6["start"]).dt.total_seconds() / 3600
    ev = w6.groupby(["airport", "year", "month"]).size().unstack("month", fill_value=0).stack().rename("n").reset_index()
    full = pd.MultiIndex.from_product([NODES, range(2016, 2023), range(1, 13)], names=["airport", "year", "month"])
    ev = ev.set_index(["airport", "year", "month"])["n"].reindex(full, fill_value=0).reset_index()
    ctx = ev[ev["year"] != 2018].groupby(["airport", "month"])["n"].agg(["mean", "std"])
    y18 = ev[ev["year"] == 2018].set_index(["airport", "month"])["n"]
    tab = ctx.join(y18.rename("2018"))
    tab["z"] = (tab["2018"] - tab["mean"]) / tab["std"].replace(0, np.nan)
    save_tab(tab.round(2).reset_index(), "A4_typickost_2018_mesiace")

    yr = w6.groupby(["airport", "year"]).agg(udalosti=("EventId", "size"), hodiny=("hours", "sum")).reset_index()
    piv = yr.pivot(index="year", columns="airport", values="udalosti")[NODES]
    save_tab(piv.reset_index(), "A4_udalosti_po_rokoch")
    rank = piv.rank(ascending=False).loc[2018]
    others = piv.drop(index=2018)
    ratio = piv.loc[2018] / others.mean()
    key("events_2018_vs_mean_ratio", ratio.round(2).to_dict())
    key("events_2018_rank_of_7", rank.astype(int).to_dict())
    key("events_total_2018_vs_mean", [int(piv.loc[2018].sum()), float(others.sum(1).mean())])
    key("months_abs_z_gt2", int((tab["z"].abs() > 2).sum()))
    key("jan_vs_jul_events_7y", [int(w6[w6.month == 1].shape[0]), int(w6[w6.month == 7].shape[0])])


def split_table() -> None:
    p = panel()
    v = p[p["valid"]]
    rows = []
    split = json.loads((path("processed") / "split.json").read_text(encoding="utf-8"))
    for name in ["main", "Q1", "Q2", "Q3", "Q4"]:
        col = f"part_{name}"
        for part in ["train", "val", "test", "gap"]:
            g = v[v[col] == part]
            r = {"rozdelenie": name, "časť": part, "hodín (letisko×h)": len(g)}
            for c in CATS:
                r[c] = int((g["cat_name"] == c).sum())
            r["priemer y"] = g["y"].mean()
            rows.append(r)
    df = save_tab(pd.DataFrame(rows), "A4_kategorie_v_rozdeleniach")
    folds_test = df[(df["rozdelenie"] != "main") & (df["časť"] == "test")][CATS].sum()
    key("folds_test_category_hours", folds_test.astype(int).to_dict())
    key("main_test_category_hours", df[(df["rozdelenie"] == "main") & (df["časť"] == "test")][CATS].iloc[0].astype(int).to_dict())
    rng = {k: {pt: [[str(pd.Timestamp(load_config()["period"]["start"]) + pd.Timedelta(hours=a)),
                     str(pd.Timestamp(load_config()["period"]["start"]) + pd.Timedelta(hours=b))] for a, b in r]
               for pt, r in v_.items()} for k, v_ in split["splits"].items()}
    rows = [{"rozdelenie": k, "časť": pt, "od (UTC)": a, "do (UTC)": b} for k, d in rng.items() for pt, r in d.items() for a, b in r]
    save_tab(pd.DataFrame(rows), "A4_rozdelenia_datumy")


def run_a4() -> None:
    join_checks()
    typical_year()
    split_table()


def main() -> None:
    for name, fn in [("A1 obsah", run_a1), ("A2 časové vlastnosti", run_a2), ("A3 vplyv počasia", run_a3),
                     ("A4 kontroly", run_a4)]:
        t = time.time()
        fn()
        print(f"{name}: {time.time() - t:.0f}s")
    dump_keys()
    print("hotovo")


if __name__ == "__main__":
    main()
