"""Príprava dát (osoba A): lety, počasie a dátový kontrakt pre modely.

    python -m src.data.prepare                  # všetky kroky (flights, weather, processed)
    python -m src.data.prepare processed        # iba vybrané kroky

flights    data/raw/flights -> data/interim/flights_clean.parquet, flights_hourly.csv, flights_dst_report.json
weather    data/raw/WeatherEvents -> data/interim/weather_*.csv|parquet, weather_report.json
processed  data/interim -> data/processed/X_nodes, Y, mask, weather_cat, timestamps, split, scaler
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data.config import NODES, STATIONS, hours_index, load_config, path


# ========== lety: čistenie a hodinová agregácia (flights)
# Čistenie letov 2018 a agregácia na hodiny (UTC).
#
# Výstupy (data/interim/):
#   flights_clean.parquet  – všetky lety, ktoré štartujú alebo pristávajú na jednom zo 6 letísk
#   flights_hourly.csv     – [8760 h × 6 letísk] agregáty odletov a príletov
#   flights_dst_report.json – kontrola spojenia / letného času
#
# Spustenie:  python -m src.data.prepare flights

COLS = [
    "FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "DepTime", "DepDelay", "DepDel15",
    "CRSArrTime", "ArrDelay", "ArrDel15", "Cancelled", "CancellationCode", "Diverted",
    "CRSElapsedTime", "Distance", "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
]
CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]


def _hhmm_to_timedelta(s: pd.Series) -> pd.Series:
    """'HHMM' -> Timedelta; '2400' = 24:00 (nasledujúci deň 00:00)."""
    v = pd.to_numeric(s, errors="coerce")
    return pd.to_timedelta(v // 100, unit="h") + pd.to_timedelta(v % 100, unit="m")


def _localize(naive: pd.Series, tz: str, report: dict, key: str) -> pd.Series:
    """Miestny čas -> naive UTC. Zaznamená neexistujúce (11. 3.) a dvojznačné (4. 11.) časy."""
    probe = naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    nat_before = naive.isna()
    bad = probe.isna() & ~nat_before
    # rozlíšenie: neexistujúci čas (jar) vs. dvojznačný (jeseň)
    is_nonexist = bad & (naive.dt.month == 3)
    is_ambig = bad & (naive.dt.month == 11)
    report[key] = {
        "nonexistent_spring_forward": int(is_nonexist.sum()),
        "ambiguous_fall_back": int(is_ambig.sum()),
        "rule": "nonexistent -> posun dopredu (shift_forward); ambiguous -> letný čas (PDT, prvý výskyt)",
    }
    loc = naive.dt.tz_localize(tz, ambiguous=np.ones(len(naive), dtype=bool), nonexistent="shift_forward")
    return loc.dt.tz_convert("UTC").dt.tz_localize(None)


def load_raw_flights(chunksize: int = 500_000) -> pd.DataFrame:
    """Načíta surové lety po blokoch a hneď filtruje na 6 letísk.

    Celý súbor má 3,25 GB; načítanie naraz spadne na počítači s ~8 GB RAM.
    Po blokoch sa v pamäti drží iba blok + lety cez naše letiská.
    """
    cfg = load_config()
    six = set(cfg["nodes"])
    parts = []
    reader = pd.read_csv(
        path("raw_flights"), engine="c", usecols=COLS, chunksize=chunksize,
        dtype={"CRSDepTime": str, "DepTime": str, "CRSArrTime": str, "Tail_Number": str,
               "Flight_Number_Reporting_Airline": str, "CancellationCode": str},
    )
    for chunk in reader:
        parts.append(chunk[chunk["Origin"].isin(six) | chunk["Dest"].isin(six)])
    f = pd.concat(parts, ignore_index=True)
    # rovnaká presnosť ako pri pôvodnom načítaní cez pyarrow
    f["FlightDate"] = pd.to_datetime(f["FlightDate"]).astype("datetime64[ms]")
    return f


def clean_flights(f: pd.DataFrame, report: dict) -> pd.DataFrame:
    cfg = load_config()
    tz = cfg["local_tz"]
    six = set(cfg["nodes"])
    report["n_rows_touching_6"] = int(len(f))
    report["crs_dep_2400"] = int((f["CRSDepTime"] == "2400").sum())
    report["crs_arr_2400"] = int((f["CRSArrTime"] == "2400").sum())

    # --- odlet (miestny čas pôvodného letiska) ---
    f["dep_local"] = f["FlightDate"] + _hhmm_to_timedelta(f["CRSDepTime"])
    dep_mask = f["Origin"].isin(six)
    f["dep_utc"] = pd.NaT
    f.loc[dep_mask, "dep_utc"] = _localize(f.loc[dep_mask, "dep_local"], tz, report, "departures_dst")
    f["dep_utc"] = pd.to_datetime(f["dep_utc"])

    # --- prílet do našich letísk (miestny čas cieľa = US/Pacific) ---
    # Dátum príletu: FlightDate alebo +1 deň – vyberie sa kandidát najbližší k dep_local + CRSElapsedTime
    # (rozdiel časových pásiem < 12 h, takže výber je jednoznačný).
    arr_mask = f["Dest"].isin(six)
    arr_tod = _hhmm_to_timedelta(f.loc[arr_mask, "CRSArrTime"])
    base = f.loc[arr_mask, "FlightDate"] + arr_tod
    expected = f.loc[arr_mask, "dep_local"] + pd.to_timedelta(f.loc[arr_mask, "CRSElapsedTime"], unit="m")
    cands = [base - pd.Timedelta(days=1), base, base + pd.Timedelta(days=1)]
    diffs = np.stack([(c - expected).abs().dt.total_seconds().fillna(np.inf).to_numpy() for c in cands])
    pick = diffs.argmin(axis=0)
    arr_local = cands[0].where(pick == 0, cands[1].where(pick == 1, cands[2]))
    f["arr_local"] = pd.NaT
    f.loc[arr_mask, "arr_local"] = arr_local
    f["arr_local"] = pd.to_datetime(f["arr_local"])
    f["arr_utc"] = pd.NaT
    f.loc[arr_mask, "arr_utc"] = _localize(f.loc[arr_mask, "arr_local"], tz, report, "arrivals_dst")
    f["arr_utc"] = pd.to_datetime(f["arr_utc"])
    report["arrival_date_shift_counts"] = {str(k - 1): int(v) for k, v in zip(*np.unique(pick, return_counts=True))}

    # --- extrémy ---
    lo, hi = cfg["target"]["clip_low"], cfg["target"]["clip_high"]
    f["DepDelay_clip"] = f["DepDelay"].clip(lo, hi)
    f["ArrDelay_clip"] = f["ArrDelay"].clip(lo, hi)
    d = f[dep_mask & f["DepDelay"].notna()]
    report["depdelay_clipped_high"] = int((d["DepDelay"] > hi).sum())
    report["depdelay_clipped_low"] = int((d["DepDelay"] < lo).sum())
    report["depdelay_clipped_share"] = float(((d["DepDelay"] > hi) | (d["DepDelay"] < lo)).mean())
    report["depdelay_max"] = float(d["DepDelay"].max())
    report["depdelay_min"] = float(d["DepDelay"].min())

    # zrušené lety nemajú DepDelay; odklonené odleteli, DepDelay majú
    report["cancelled_with_depdelay"] = int((f["Cancelled"].eq(1) & f["DepDelay"].notna()).sum())
    report["notcancelled_without_depdelay"] = int((f["Cancelled"].eq(0) & f["DepDelay"].isna() & dep_mask).sum())
    return f


def hourly(f: pd.DataFrame) -> pd.DataFrame:
    """Hodinové agregáty pre každé letisko na plnej osi 8 760 h (UTC)."""
    idx = hours_index()
    out = []
    for node in NODES:
        dep = f[f["Origin"] == node].copy()
        dep["hour"] = dep["dep_utc"].dt.floor("h")
        flown = dep[(dep["Cancelled"] == 0) & dep["DepDelay"].notna()]
        g_all = dep.groupby("hour")
        g = flown.groupby("hour")
        h = pd.DataFrame(index=idx)
        h["n_sched"] = g_all.size()
        h["n_cancelled"] = g_all["Cancelled"].sum()
        h["n_diverted"] = g_all["Diverted"].sum()
        h["n_dep"] = g.size()
        h["dep_delay_mean"] = g["DepDelay_clip"].mean()
        h["dep_delay_mean_raw"] = g["DepDelay"].mean()
        h["dep_delay_median"] = g["DepDelay"].median()
        h["dep_del15_share"] = g["DepDel15"].mean()
        for c in CAUSES:
            h[f"dep_{c}_sum"] = g[c].sum(min_count=1)

        arr = f[(f["Dest"] == node)].copy()
        arr["hour"] = arr["arr_utc"].dt.floor("h")
        landed = arr[(arr["Cancelled"] == 0) & (arr["Diverted"] == 0) & arr["ArrDelay"].notna()]
        ga = landed.groupby("hour")
        h["n_arr_sched"] = arr.groupby("hour").size()
        h["n_arr"] = ga.size()
        h["arr_delay_mean"] = ga["ArrDelay_clip"].mean()

        cnt = ["n_sched", "n_cancelled", "n_diverted", "n_dep", "n_arr_sched", "n_arr"]
        h[cnt] = h[cnt].fillna(0).astype(int)
        h["cancel_share"] = (h["n_cancelled"] / h["n_sched"]).where(h["n_sched"] > 0, 0.0)
        h.insert(0, "airport", node)
        out.append(h.rename_axis("time_utc").reset_index())
    return pd.concat(out, ignore_index=True)


def main_flights() -> None:
    report: dict = {}
    f = load_raw_flights()
    f = clean_flights(f, report)
    # lety mimo osi 2018 v UTC (1. 1. ráno UTC = 31. 12. 2017 miestne; 31. 12. večer miestne = 2019 UTC)
    idx = hours_index()
    dep6 = f["dep_utc"].notna()
    report["departures_outside_utc_year"] = int((dep6 & ~f["dep_utc"].dt.floor("h").isin(idx)).sum())

    keep = [c for c in f.columns if c not in ("CRSDepTime", "DepTime", "CRSArrTime")] + ["CRSDepTime", "CRSArrTime"]
    f[keep].to_parquet(path("interim") / "flights_clean.parquet", index=False)
    hf = hourly(f)
    hf.to_csv(path("interim") / "flights_hourly.csv", index=False)
    report["hourly_rows"] = int(len(hf))
    with open(path("interim") / "flights_dst_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


# ========== počasie: udalosti -> hodinové kategórie (weather)
# Počasie po hodinách (UTC).
#
# Udalosť je aktívna v hodine [h, h+1), ak sa s ňou prekrýva interval [StartTime, EndTime).
# Zrážky udalosti sa rozdelia do hodín úmerne prekryvu (v minútach).
#
# Výstupy (data/interim/):
#   weather_events_6.csv          – udalosti 2016–2022 na 6 letiskách (kontext, typickosť 2018)
#   weather_region_events.csv     – udalosti v mriežke regiónu (počasie pre D, variant E2)
#   weather_hourly.csv            – [8 760 h × 6 letísk]: one-hot typy, závažnosť, zrážky, kategória
#   weather_region_hourly.parquet – riedka tabuľka (stanica × hodina) pre všetky stanice regiónu
#   weather_stations_region.csv   – stanice regiónu so súradnicami a bunkou mriežky
#
# Spustenie:  python -m src.data.prepare weather

CAT = {"clear": 0, "rain_light": 1, "rain_heavy": 2, "fog": 3, "snow": 4}


def load_raw_weather() -> pd.DataFrame:
    w = pd.read_csv(path("raw_weather"), engine="pyarrow")
    w = w.rename(columns={"StartTime(UTC)": "start", "EndTime(UTC)": "end", "Precipitation(in)": "precip"})
    w["start"] = pd.to_datetime(w["start"])
    w["end"] = pd.to_datetime(w["end"])
    return w


def region_mask(w: pd.DataFrame) -> pd.Series:
    g = load_config()["grid"]
    return (w["LocationLat"].ge(g["lat_min"]) & w["LocationLat"].lt(g["lat_max"])
            & w["LocationLng"].ge(g["lon_min"]) & w["LocationLng"].lt(g["lon_max"]))


def event_category(ev: pd.DataFrame) -> pd.Series:
    """Kategória jednej udalosti (pred prioritou v rámci hodiny)."""
    c = pd.Series(CAT["clear"], index=ev.index)
    t, s = ev["Type"], ev["Severity"]
    c[(t == "Rain") & (s == "Light")] = CAT["rain_light"]
    c[t == "Precipitation"] = CAT["rain_light"]
    c[(t == "Rain") & s.isin(["Moderate", "Heavy"])] = CAT["rain_heavy"]
    c[t.isin(["Storm", "Hail"])] = CAT["rain_heavy"]
    c[t == "Fog"] = CAT["fog"]
    c[t == "Snow"] = CAT["snow"]
    # Cold -> Jasno (0): nejde o zrážky ani zníženú viditeľnosť
    return c


# priorita pri prekryve: Sneh > Hmla > Dážď silný > Dážď slabý > Jasno
PRIORITY = np.array([0, 1, 2, 3, 4])  # rank podľa kódu kategórie (index = kód)


def explode_hours(ev: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """Udalosti -> riadky (udalosť, hodina) s minútami prekryvu, orezané na [t0, t1]."""
    ev = ev[(ev["end"] > t0) & (ev["start"] < t1 + pd.Timedelta(hours=1))].copy()
    ev["dur_min"] = ((ev["end"] - ev["start"]).dt.total_seconds() / 60).clip(lower=1)
    h_start = ev["start"].dt.floor("h")
    h_end = (ev["end"] - pd.Timedelta(seconds=1)).dt.floor("h")
    n = ((h_end - h_start) / pd.Timedelta(hours=1)).astype(int).clip(lower=0) + 1
    rep = ev.loc[ev.index.repeat(n)].copy()
    offs = np.concatenate([np.arange(k) for k in n.to_numpy()])
    rep["hour"] = h_start.loc[rep.index].to_numpy() + pd.to_timedelta(offs, unit="h")
    a = np.maximum(rep["start"].to_numpy(), rep["hour"].to_numpy())
    b = np.minimum(rep["end"].to_numpy(), (rep["hour"] + pd.Timedelta(hours=1)).to_numpy())
    rep["overlap_min"] = (b - a) / np.timedelta64(1, "m")
    rep = rep[rep["overlap_min"] > 0]
    rep["precip_h"] = rep["precip"].fillna(0) * rep["overlap_min"] / rep["dur_min"]
    rep = rep[(rep["hour"] >= t0) & (rep["hour"] <= t1)]
    return rep


def aggregate(rep: pd.DataFrame, key: str) -> pd.DataFrame:
    """(key, hour) -> one-hot typov, max závažnosť, zrážky, aktívne minúty, kategória."""
    cfg = load_config()
    sev = rep["Severity"].map(cfg["severity_map"]).fillna(1)
    rep = rep.assign(sev=sev, cat=event_category(rep))
    g = rep.groupby([key, "hour"])
    out = pd.DataFrame({
        "severity": g["sev"].max(),
        "precip_in": g["precip_h"].sum(),
        "active_min": g["overlap_min"].sum().clip(upper=60),
        "weather_cat": g["cat"].max(),   # kódy sú zoradené podľa priority
        "n_events": g.size(),
    })
    for t in cfg["weather_types"]:
        out[f"type_{t}"] = rep.assign(x=(rep["Type"] == t).astype(int)).groupby([key, "hour"])["x"].max()
    return out.reset_index()


def main_weather() -> None:
    cfg = load_config()
    report: dict = {}
    w = load_raw_weather()
    stations6 = [STATIONS[n] for n in NODES]

    w6 = w[w["AirportCode"].isin(stations6)].copy()
    w6.to_csv(path("interim") / "weather_events_6.csv", index=False)
    report["events_6_total"] = int(len(w6))
    report["events_6_2018"] = int((w6["start"].dt.year == 2018).sum())
    report["events_6_negative_duration"] = int((w6["end"] < w6["start"]).sum())

    reg = w[region_mask(w)].copy()
    g = cfg["grid"]
    reg["grid_row"] = ((g["lat_max"] - reg["LocationLat"]) // g["cell_deg"]).astype(int)   # riadok 0 = sever
    reg["grid_col"] = ((reg["LocationLng"] - g["lon_min"]) // g["cell_deg"]).astype(int)   # stĺpec 0 = západ
    stations = (reg.groupby("AirportCode")[["LocationLat", "LocationLng", "grid_row", "grid_col", "City", "State", "TimeZone"]]
                .first().reset_index())
    stations["is_node"] = stations["AirportCode"].isin(stations6)
    stations.to_csv(path("interim") / "weather_stations_region.csv", index=False)
    report["region_stations"] = int(len(stations))
    report["region_events_total"] = int(len(reg))
    report["region_rule"] = "lat in [32, 49), lon in [-125, -116) – polootvorené intervaly mriežky 17x9"

    t0 = pd.Timestamp(cfg["period"]["weather_load_from"])
    t1 = pd.Timestamp(cfg["period"]["end"])
    reg_win = reg[(reg["end"] > t0) & (reg["start"] <= t1 + pd.Timedelta(hours=1))]
    reg_win.to_csv(path("interim") / "weather_region_events.csv", index=False)

    rep = explode_hours(reg_win, t0, t1)
    agg_region = aggregate(rep, "AirportCode")
    agg_region.to_parquet(path("interim") / "weather_region_hourly.parquet", index=False)

    # 6 letísk na plnej osi (od 30. 12. 2017 kvôli vstupnému oknu)
    full_idx = pd.date_range(t0, t1, freq="h")
    a6 = agg_region[agg_region["AirportCode"].isin(stations6)]
    frames = []
    for node in NODES:
        sub = a6[a6["AirportCode"] == STATIONS[node]].set_index("hour").reindex(full_idx)
        sub = sub.drop(columns="AirportCode")
        sub = sub.fillna({c: 0 for c in sub.columns})
        sub.insert(0, "airport", node)
        frames.append(sub.rename_axis("time_utc").reset_index())
    wh = pd.concat(frames, ignore_index=True)
    int_cols = ["severity", "weather_cat", "n_events"] + [c for c in wh.columns if c.startswith("type_")]
    wh[int_cols] = wh[int_cols].astype(int)
    wh.to_csv(path("interim") / "weather_hourly.csv", index=False)

    in2018 = wh[wh["time_utc"].isin(hours_index())]
    names = cfg["weather_categories"]
    report["hours_per_category_2018_all"] = {names[k]: int(v) for k, v in in2018["weather_cat"].value_counts().sort_index().items()}
    report["hours_with_event_share_2018"] = in2018.groupby("airport").apply(
        lambda d: round(float((d["n_events"] > 0).mean()), 4), include_groups=False).to_dict()
    with open(path("interim") / "weather_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


# ========== dátový kontrakt pre modely (processed)
# Zostavenie súborov dátového kontraktu (data/processed/).
#
#   X_nodes.npy      [T, 6, F] float32 – surové (nenormalizované) príznaky uzlov
#   Y.npy            [T, 6]    float32 – cieľ: priemerný DepDelay (min, orezaný), 0 tam, kde mask = 0
#   mask.npy         [T, 6]    uint8   – 1 = platná hodina (>= 3 uskutočnené odlety)
#   weather_cat.npy  [T, 6]    int8    – 0 Jasno, 1 Dážď slabý, 2 Dážď stredný/silný, 3 Hmla, 4 Sneh
#   feature_names.json                  – názvy F príznakov a ktoré sa normalizujú
#   timestamps.csv                      – index -> čas UTC/miestny, časti rozdelení
#   split.json                          – hlavné rozdelenie + 4 štvrťročné foldy (rozsahy indexov)
#   scaler.json                         – μ, σ z tréningovej časti každého rozdelenia
#
# Spustenie:  python -m src.data.prepare processed

FEATURES = [
    # (názov, normalizovať?)
    ("wc_jasno", False), ("wc_dazd_slaby", False), ("wc_dazd_silny", False), ("wc_hmla", False), ("wc_sneh", False),
    ("severity", True), ("precip_in", True), ("weather_active_frac", True), ("hours_since_event", True),
    ("n_sched", True), ("y_lag", True), ("y_valid", False), ("del15_share", True), ("cancel_share", True),
    ("n_arr", True), ("arr_delay_mean", True),
    ("hod_sin", False), ("hod_cos", False), ("dow_sin", False), ("dow_cos", False), ("doy_sin", False), ("doy_cos", False),
]
FEATURE_NAMES = [f for f, _ in FEATURES]
NORMALIZE = [f for f, n in FEATURES if n]
# príznaky, ktoré sú pri neplatnej hodine nastavené na 0 a po normalizácii sa majú znovu vynulovať
MASKED_BY = {"y_lag": "y_valid", "del15_share": "y_valid", "arr_delay_mean": "n_arr"}
HOURS_SINCE_CAP = 48


def _hours_since_event(wh_node: pd.DataFrame) -> pd.Series:
    """Počet hodín od poslednej hodiny s udalosťou počasia (kategória > 0), orezané na 48."""
    active = (wh_node["weather_cat"] > 0).to_numpy()
    out = np.empty(len(active))
    last = -10_000
    for i, a in enumerate(active):
        if a:
            last = i
        out[i] = min(i - last, HOURS_SINCE_CAP)
    return pd.Series(out, index=wh_node.index)


def build_arrays():
    cfg = load_config()
    idx = hours_index()
    T, N, F = len(idx), len(NODES), len(FEATURES)
    fh = pd.read_csv(path("interim") / "flights_hourly.csv", parse_dates=["time_utc"])
    wh = pd.read_csv(path("interim") / "weather_hourly.csv", parse_dates=["time_utc"])

    local = idx.tz_localize("UTC").tz_convert(cfg["local_tz"])
    hod = local.hour + local.minute / 60
    dow = local.day_of_week
    doy = local.day_of_year - 1
    cyc = {
        "hod_sin": np.sin(2 * np.pi * hod / 24), "hod_cos": np.cos(2 * np.pi * hod / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
    }

    X = np.zeros((T, N, F), dtype=np.float32)
    Y = np.zeros((T, N), dtype=np.float32)
    M = np.zeros((T, N), dtype=np.uint8)
    C = np.zeros((T, N), dtype=np.int8)
    k = {f: i for i, f in enumerate(FEATURE_NAMES)}
    min_dep = cfg["target"]["mask_min_departures"]

    for j, node in enumerate(NODES):
        f = fh[fh["airport"] == node].set_index("time_utc").reindex(idx)
        w_full = wh[wh["airport"] == node].set_index("time_utc").sort_index()
        hs = _hours_since_event(w_full).reindex(idx)
        w = w_full.reindex(idx)

        valid = (f["n_dep"] >= min_dep).to_numpy()
        M[:, j] = valid
        Y[:, j] = np.where(valid, f["dep_delay_mean"].fillna(0), 0)
        C[:, j] = w["weather_cat"].to_numpy()

        for c in range(5):
            X[:, j, c] = (w["weather_cat"] == c).to_numpy()
        X[:, j, k["severity"]] = w["severity"]
        X[:, j, k["precip_in"]] = w["precip_in"]
        X[:, j, k["weather_active_frac"]] = w["active_min"] / 60
        X[:, j, k["hours_since_event"]] = hs
        X[:, j, k["n_sched"]] = f["n_sched"]
        X[:, j, k["y_lag"]] = Y[:, j]
        X[:, j, k["y_valid"]] = valid
        X[:, j, k["del15_share"]] = np.where(valid, f["dep_del15_share"].fillna(0), 0)
        X[:, j, k["cancel_share"]] = f["cancel_share"]
        X[:, j, k["n_arr"]] = f["n_arr"]
        X[:, j, k["arr_delay_mean"]] = f["arr_delay_mean"].where(f["n_arr"] > 0, 0).fillna(0)
        for name, v in cyc.items():
            X[:, j, k[name]] = v
    assert np.isfinite(X).all()
    return idx, local, X, Y, M, C


def _ts(s: str, idx: pd.DatetimeIndex) -> int:
    return int(idx.get_loc(pd.Timestamp(s)))


def _runs(labels: np.ndarray, value: str) -> list[list[int]]:
    """Súvislé úseky indexov, kde labels == value (vrátane koncov)."""
    m = labels == value
    out, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    return out


def _apply_gaps(labels: np.ndarray, gap: int) -> np.ndarray:
    """Na každej hranici dvoch rôznych častí vloží medzeru `gap` hodín.
    Medzera sa nikdy neberie z testu; pri hranici tréning→validácia sa berie z tréningu."""
    lab = labels.copy()
    bounds = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    for b in bounds:
        left, right = labels[b - 1], labels[b]
        if right == "test" or (left in ("train", "val") and right in ("train", "val")):
            lab[max(0, b - gap):b] = "gap"          # odrež koniec ľavého bloku
        else:                                        # left == test
            lab[b:min(len(lab), b + gap)] = "gap"   # odrež začiatok pravého bloku
    return lab


def build_splits(idx: pd.DatetimeIndex) -> tuple[dict, pd.DataFrame]:
    cfg = load_config()["split"]
    gap = cfg["gap_hours"]
    T = len(idx)
    labels_all = {}

    lab = np.full(T, "none", dtype=object)
    for part, (a, b) in cfg["main"].items():
        lab[_ts(a, idx):_ts(b, idx) + 1] = part
    labels_all["main"] = _apply_gaps(lab, gap)

    for fold in cfg["folds"]:
        lab = np.full(T, "train", dtype=object)
        a, b = _ts(fold["test"][0], idx), _ts(fold["test"][1], idx)
        lab[a:b + 1] = "test"
        # validácia = posledný kalendárny mesiac tréningu
        last_train = max(i for i in range(T) if lab[i] == "train")
        month = idx[last_train].to_period("M")
        mstart = _ts(str(month.start_time), idx)
        lab[mstart:last_train + 1] = "val"
        labels_all[fold["name"]] = _apply_gaps(lab, gap)

    split = {
        "description": ("Rozsahy sú inkluzívne indexy do časovej osi (timestamps.csv). Vzorka s posledným vstupným "
                        "indexom t0 patrí do časti P, ak všetky hodiny t0-L+1 … t0+max(H) ležia v jednom rozsahu P. "
                        f"Medzi časťami je medzera {gap} h (L + max H); z testu sa nikdy neodrezáva."),
        "gap_hours": gap,
        "splits": {name: {p: _runs(lab, p) for p in ("train", "val", "test")} for name, lab in labels_all.items()},
    }
    labels_df = pd.DataFrame({f"part_{k}": v for k, v in labels_all.items()})
    return split, labels_df


def build_scalers(X: np.ndarray, Y: np.ndarray, M: np.ndarray, split: dict) -> dict:
    k = {f: i for i, f in enumerate(FEATURE_NAMES)}
    out = {"feature_names": FEATURE_NAMES, "normalized": NORMALIZE, "masked_by": MASKED_BY, "splits": {}}
    for name, parts in split["splits"].items():
        tr = np.zeros(X.shape[0], dtype=bool)
        for a, b in parts["train"]:
            tr[a:b + 1] = True
        feats = {}
        for f in FEATURE_NAMES:
            if f not in NORMALIZE:
                feats[f] = {"mu": 0.0, "sigma": 1.0}
                continue
            v = X[tr, :, k[f]]
            if f in MASKED_BY:
                v = v[X[tr, :, k[MASKED_BY[f]]] > 0]
            v = v.ravel()
            sd = float(v.std())
            feats[f] = {"mu": float(v.mean()), "sigma": sd if sd > 1e-8 else 1.0}
        yv = Y[tr][M[tr] > 0]
        out["splits"][name] = {"features": feats, "y": {"mu": float(yv.mean()), "sigma": float(yv.std())}}
    return out


def main_processed() -> None:
    cfg = load_config()
    P = path("processed")
    idx, local, X, Y, M, C = build_arrays()
    split, labels = build_splits(idx)
    scaler = build_scalers(X, Y, M, split)

    np.save(P / "X_nodes.npy", X)
    np.save(P / "Y.npy", Y)
    np.save(P / "mask.npy", M)
    np.save(P / "weather_cat.npy", C)
    ts = pd.DataFrame({
        "t": np.arange(len(idx)), "time_utc": idx,
        "time_local": local.tz_localize(None), "hour_local": local.hour,
        "dow_local": local.day_of_week, "month": idx.month,
    })
    pd.concat([ts, labels], axis=1).to_csv(P / "timestamps.csv", index=False)
    meta = {
        "nodes": NODES, "features": FEATURE_NAMES, "normalized": NORMALIZE, "masked_by": MASKED_BY,
        "weather_categories": cfg["weather_categories"],
        "shapes": {"X_nodes": list(X.shape), "Y": list(Y.shape), "mask": list(M.shape), "weather_cat": list(C.shape)},
        "notes": [
            "X_nodes je nenormalizovaný; normalizuje WindowDataset podľa scaler.json.",
            "y_lag/del15_share sú 0 tam, kde y_valid = 0; arr_delay_mean je 0, kde n_arr = 0.",
            "Čas = koniec plánovanej hodiny odletu (CRSDepTime) v UTC; hodina t pokrýva [t, t+1).",
        ],
    }
    with open(P / "feature_names.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    with open(P / "split.json", "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2, ensure_ascii=False)
    with open(P / "scaler.json", "w", encoding="utf-8") as fh:
        json.dump(scaler, fh, indent=2, ensure_ascii=False)

    names = cfg["weather_categories"]
    print("shapes", meta["shapes"])
    print("valid hours per node", dict(zip(NODES, M.sum(0).tolist())))
    print("valid airport-hours per category:", {names[c]: int(((C == c) & (M > 0)).sum()) for c in range(5)})
    print("mean Y valid per category:", {names[c]: round(float(Y[(C == c) & (M > 0)].mean()), 2) for c in range(5)})
    print(json.dumps(split["splits"], indent=None))


STEPS = {"flights": main_flights, "weather": main_weather, "processed": main_processed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", help="flights | weather | processed (predvolene všetky)")
    steps = ap.parse_args().steps or list(STEPS)
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"neznámy krok {s}; možnosti: {', '.join(STEPS)}")
        print("==", s)
        STEPS[s]()


if __name__ == "__main__":
    main()
