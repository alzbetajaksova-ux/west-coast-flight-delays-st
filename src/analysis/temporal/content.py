"""A1 – Obsah a charakteristiky dát: rozsah, rozdelenie DepDelay, príčiny meškania, hodinový cieľ,
počet hodín podľa kategórie počasia a trvanie udalostí."""
from __future__ import annotations

import json

import pandas as pd
from scipy import stats

from src.analysis.temporal.common import CATS, NODES, departures, flights, key, panel, save_tab
from src.data.config import path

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


def run() -> None:
    overview()
    depdelay_distribution()
    delay_causes()
    hourly_target()
    weather_events()
