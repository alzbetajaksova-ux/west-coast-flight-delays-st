"""A2 – Časové vlastnosti: denný, týždenný a ročný profil meškania a počasia, ACF/PACF, stacionarita."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.analysis.temporal.common import (AP_COLORS, CATS, CAT_COLORS, DOW_SK, MONTHS_SK, NODES, departures, key,
                                          panel, plt, save_fig, save_tab)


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


def run() -> None:
    profiles()
    acf_analysis()
