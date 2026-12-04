"""Obrázky kapitoly 3 (osoba C) -> results/figures/C/.

    python -m src.eval.figures_c

Predpoklad: predikcie v results/ (TGCN behy + baseline od A) a tabuľky z `python -m src.eval.run_c`
(hlavné rozdelenie aj --split folds). Štýl grafov a farby kategórií sú prevzaté od A
(src/analysis/temporal/common.py), aby kapitoly vyzerali jednotne.

  C1_mae_podla_horizontu.png   MAE vs. horizont – hlavný test a 4 foldy, s 95 % CI
  C2_oversmoothing.png         váha vlastného uzla v GCN, prínos grafu (vs. A = I), prínos skip cesty
  C3_mae_podla_pocasia.png     MAE podľa počasia (foldy, h = 1 a 6), s n a 95 % CI
  C4_mae_podla_letisk.png      MAE podľa letiska (hlavný test, h = 1 a 6)
  C5_priklad_sfo.png           skutočné vs. predikované meškanie v SFO počas dažďa (h = 1 a h = 3,
                               TGCN, TGCNSkip, ConvLSTM, CNN-LSTM, VARX)
  C6_priebeh_treningu.png      validačná MAE po epochách
"""
from __future__ import annotations

import json

import matplotlib.dates as mdates
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd

from src.analysis.temporal.common import CAT_COLORS, CATS, NODES, plt  # nastaví aj rcParams od A
from src.data.config import path
from src.eval.compare import average_seeds, cell_mask, figures_dir, load, pairwise_table, tables_dir
from src.graph.adjacency import load_adj

RES, TAB, FIG = path("results"), tables_dir(), figures_dir()
SEEDS = (42, 43, 44)
FOLDS = ["Q1", "Q2", "Q3", "Q4"]
ADJS = ["flights", "dist", "chain"]

STYLE = {  # farby baseline ako v A5_baseline.png
    "persistence": ("persistence", "#9aa5b1", "-"),
    "seasonal_ar1": ("sezónny + AR(1)", "#2e8b57", "-"),
    "linear_varx": ("lineárny VARX", "#1f5fa8", "-"),
    "tgcn_flights": ("TGCN flights", "#e67e73", "--"),
    "tgcn_identity": ("TGCN A = I", "#b39ddb", "--"),
    "tgcnskip_flights": ("TGCNSkip flights", "#c0392b", "-"),
    "tgcnskip_identity": ("TGCNSkip A = I", "#6a3d9a", "-"),
    "convlstm_E1": ("ConvLSTM E1", "#e69f00", "-"),
    "convlstm_E2": ("ConvLSTM E2", "#f0c75e", "--"),
    "cnnlstm_E1": ("CNN-LSTM E1 (D)", "#009e73", "-"),
    "cnnlstm_E2": ("CNN-LSTM E2 (D)", "#7fcdbb", "--"),
}
ADJ_COL = {"flights": "#c0392b", "dist": "#e6550d", "chain": "#7f8c8d"}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  ", name)


def preds(model: str, split: str) -> dict:
    parts = FOLDS if split == "folds" else [split]
    if model in ("persistence", "seasonal_ar1", "linear_varx", "seasonal"):
        return load([RES / f"preds_{model}_{p}.npz" for p in parts])
    return average_seeds([load([RES / f"preds_{model}_{p}_s{s}.npz" for p in parts]) for s in SEEDS])


def errbar(ax, x, df, **kw):
    y = df["MAE"].to_numpy()
    ax.errorbar(x, y, yerr=[y - df["MAE_lo"].to_numpy(), df["MAE_hi"].to_numpy() - y], capsize=3, **kw)


# ---------------------------------------------------------------------------
def fig_horizon() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, split, models, title in [
        (axes[0], "main", ["persistence", "seasonal_ar1", "linear_varx", "tgcn_flights", "tgcn_identity",
                           "tgcnskip_flights"], "Hlavný test (nov–dec), 3 seedy"),
        (axes[1], "folds", ["persistence", "seasonal_ar1", "linear_varx", "tgcnskip_identity",
                            "tgcnskip_flights"], "4 štvrťročné foldy spolu, 3 seedy")]:
        df = pd.read_csv(TAB / f"C_{split}_by_horizon.csv")
        for i, m in enumerate(models):
            d = df[df.model == m].sort_values("horizon")
            lab, col, ls = STYLE[m]
            errbar(ax, d["horizon"] + (i - len(models) / 2) * 0.06, d, color=col, ls=ls, marker="o", label=lab)
        ax.set_xticks([1, 3, 6])
        ax.set_xlabel("horizont h (hodiny)")
        ax.set_title(title)
    axes[0].set_ylabel("MAE (min, 95 % CI)")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].legend(loc="upper left", fontsize=9)
    save(fig, "C1_mae_podla_horizontu")


def fig_oversmoothing() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})

    # (a) váha vlastného uzla v D^-1/2 (A+I) D^-1/2
    ax = axes[0]
    w = {}
    for a in ADJS + ["identity"]:
        A = load_adj(a) + np.eye(6)
        d = A.sum(1)
        w[a] = np.diag(A / np.sqrt(np.outer(d, d)))
    x = np.arange(6)
    for i, a in enumerate(ADJS):
        ax.bar(x + (i - 1) * 0.27, w[a], 0.27, color=ADJ_COL[a], label=a)
    ax.axhline(1, color="#6a3d9a", lw=1, ls="--", label="A = I (1,0)")
    ax.set_xticks(x, NODES)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("váha vlastného letiska v GCN")
    ax.set_title("(a) Koľko z vlastného signálu ostane")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4)

    # (b) prínos grafu: model s maticou − ten istý model s A = I
    ax = axes[1]
    m = {f"{f}_{a}": preds(f"{f}_{a}", "main") for f in ("tgcn", "tgcnskip") for a in ADJS + ["identity"]}
    pairs = [(f"{f}_{a}", f"{f}_identity") for f in ("tgcn", "tgcnskip") for a in ADJS]
    pw = pairwise_table(m, pairs=pairs, by=("horizon",))
    pw.round(4).to_csv(TAB / "C_main_graf_vs_identity.csv", index=False)
    _delta_bars(ax, pw, lambda r: (r["A"].split("_")[0], r["A"].split("_")[1]))
    ax.set_title("(b) Prínos grafu: matica − A = I (hlavný test)")

    # (c) prínos skip cesty pri rovnakej matici
    ax = axes[2]
    sk = pd.read_csv(TAB / "C_main_skip_vs_tgcn.csv")
    sk = sk[sk.A != "tgcnskip_identity"]
    _delta_bars(ax, sk, lambda r: ("skip", r["A"].split("_")[1]))
    ax.set_title("(c) Prínos skip cesty: TGCNSkip − TGCN")
    fig.text(0.5, -0.02, "záporné ΔMAE = lepšie; chybové úsečky = 95 % párový blokový bootstrap po dňoch",
             ha="center", fontsize=9, color="#555")
    save(fig, "C2_oversmoothing")


def _delta_bars(ax, df, key) -> None:
    groups = sorted({key(r) for _, r in df.iterrows()}, key=lambda k: (k[0] != "tgcn", ADJS.index(k[1])))
    x = np.arange(3)
    wdt = 0.8 / len(groups)
    for i, g in enumerate(groups):
        d = df[[key(r) == g for _, r in df.iterrows()]].sort_values("horizon")
        y = d["dMAE"].to_numpy()
        hatch = None if g[0] in ("tgcnskip", "skip") else "//"
        lab = f"{'TGCN' if g[0] == 'tgcn' else 'TGCNSkip' if g[0] == 'tgcnskip' else ''} {g[1]}".strip()
        ax.bar(x + (i - (len(groups) - 1) / 2) * wdt, y, wdt, color=ADJ_COL[g[1]], hatch=hatch, alpha=0.85,
               edgecolor="white", label=lab,
               yerr=[y - d["dMAE_lo"].to_numpy(), d["dMAE_hi"].to_numpy() - y], capsize=2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, ["h = 1", "h = 3", "h = 6"])
    ax.set_ylabel("ΔMAE (min)")
    ax.legend(fontsize=8, ncol=2)


def fig_weather() -> None:
    df = pd.read_csv(TAB / "C_folds_by_weather.csv")
    models = ["persistence", "seasonal_ar1", "linear_varx", "tgcnskip_identity", "tgcnskip_flights"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    for ax, h in zip(axes, (1, 6)):
        x = np.arange(len(CATS))
        wdt = 0.8 / len(models)
        for i, m in enumerate(models):
            d = df[(df.model == m) & (df.horizon == h)].set_index("weather_cat").reindex(CATS)
            y = d["MAE"].to_numpy()
            lab, col, _ = STYLE[m]
            ax.bar(x + (i - (len(models) - 1) / 2) * wdt, y, wdt, color=col, label=lab,
                   yerr=[y - d["MAE_lo"].to_numpy(), d["MAE_hi"].to_numpy() - y], capsize=2)
        n = df[(df.model == models[0]) & (df.horizon == h)].set_index("weather_cat").reindex(CATS)["n"]
        ax.set_xticks(x, [f"{c}\n(n={int(k)})" for c, k in zip(CATS, n)])
        ax.set_title(f"MAE podľa počasia, h = {h} (4 foldy spolu)")
    axes[0].set_ylabel("MAE (min, 95 % CI)")
    axes[0].legend(fontsize=9, loc="upper left")
    fig.text(0.5, -0.02, "Sneh: iba v teste foldu Q1, tréning Q1 neobsahuje ani hodinu snehu",
             ha="center", fontsize=9, color="#555")
    save(fig, "C3_mae_podla_pocasia")


def fig_airports() -> None:
    df = pd.read_csv(TAB / "C_main_by_airport.csv")
    models = ["linear_varx", "tgcn_flights", "tgcn_identity", "tgcnskip_flights"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, h in zip(axes, (1, 6)):
        x = np.arange(6)
        wdt = 0.8 / len(models)
        for i, m in enumerate(models):
            d = df[(df.model == m) & (df.horizon == h)].set_index("airport").reindex(NODES)
            y = d["MAE"].to_numpy()
            lab, col, _ = STYLE[m]
            ax.bar(x + (i - (len(models) - 1) / 2) * wdt, y, wdt, color=col, label=lab,
                   hatch="//" if m.startswith("tgcn_") else None, edgecolor="white",
                   yerr=[y - d["MAE_lo"].to_numpy(), d["MAE_hi"].to_numpy() - y], capsize=2)
        ax.set_xticks(x, NODES)
        ax.set_title(f"MAE podľa letiska, h = {h} (hlavný test)")
    axes[0].set_ylabel("MAE (min, 95 % CI)")
    axes[0].legend(fontsize=9, ncol=2, loc="upper left")
    save(fig, "C4_mae_podla_letisk")


def fig_example() -> None:
    """3 dni v teste s najväčším počtom hodín dažďa v SFO.
    Hore h = 1 (oversmoothing štandardného TGCN), dole h = 3 (graf vs. mriežka: TGCNSkip, ConvLSTM, CNN-LSTM)."""
    ts = pd.read_csv(path("processed") / "timestamps.csv", parse_dates=["time_local"])
    tl_all = ts["time_local"].to_numpy()
    P = {m: preds(m, "main") for m in ["linear_varx", "tgcn_flights", "tgcnskip_flights", "convlstm_E1", "cnnlstm_E1"]}
    ref = P["tgcnskip_flights"]
    j = NODES.index("SFO")
    # výber dní podľa cieľovej hodiny pre h = 1 (rovnaké okno pre oba panely)
    t1 = ref["t0"] + 1
    rain1 = np.isin(ref["weather_cat"][:, 0, j], [1, 2])
    day1 = (t1 - t1[0]) // 24
    start_day = int(pd.Series(rain1).groupby(day1).sum().rolling(3).sum().idxmax()) - 2
    t_lo, t_hi = t1[0] + 24 * start_day, t1[0] + 24 * (start_day + 3)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    panels = [(0, ["linear_varx", "tgcn_flights", "tgcnskip_flights"], "a) h = 1: oversmoothing štandardného TGCN"),
              (1, ["linear_varx", "tgcnskip_flights", "convlstm_E1", "cnnlstm_E1"],
               "b) h = 3: graf (TGCNSkip) vs. mriežka (ConvLSTM, CNN-LSTM)")]
    for ax, (k, models, title) in zip(axes, panels):
        h = int(ref["horizons"][k])
        t = ref["t0"] + h
        sel = (t >= t_lo) & (t < t_hi)
        tl = tl_all[t[sel]]
        ok = ref["mask"][sel, k, j] > 0
        for i in np.flatnonzero(np.isin(ref["weather_cat"][sel, k, j], [1, 2])):
            c = CAT_COLORS[CATS[ref["weather_cat"][sel][i, k, j]]]
            ax.axvspan(tl[i], tl[i] + np.timedelta64(1, "h"), color=c, alpha=0.25, lw=0)
        ax.plot(tl, np.where(ok, ref["y_true"][sel, k, j], np.nan), color="black", lw=1.8, marker="o", ms=3,
                label="skutočnosť")
        for m in models:
            lab, col, ls = STYLE[m]
            ax.plot(tl, np.where(ok, P[m]["y_pred"][sel, k, j], np.nan), color=col, ls=ls, lw=1.5, label=lab)
        ax.plot([], [], color=CAT_COLORS["Dážď slabý"], alpha=0.5, lw=8, label="dážď v SFO (slabý)")
        ax.plot([], [], color=CAT_COLORS["Dážď stredný/silný"], alpha=0.5, lw=8, label="dážď v SFO (stredný/silný)")
        ax.set_ylabel("priemerné meškanie odletov (min)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(fontsize=9, ncol=3, loc="upper left")
    axes[1].set_xlabel("miestny čas cieľovej hodiny (US/Pacific)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d. %m. %H:%M"))
    fig.suptitle(f"SFO: predikcia vs. skutočnosť, {pd.Timestamp(tl_all[t_lo]):%d. %m.}–"
                 f"{pd.Timestamp(tl_all[t_hi - 1]):%d. %m. %Y} (3 dni s najviac hodinami dažďa v teste, priemer 3 seedov)")
    save(fig, "C5_priklad_sfo")


def fig_training() -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in ["tgcn_flights", "tgcn_identity", "tgcnskip_flights", "tgcnskip_identity"]:
        lab, col, ls = STYLE[m]
        labeled = False
        for s in SEEDS:
            f = RES / "logs" / "C" / f"{m}_main_s{s}.json"
            if not f.exists():
                continue
            log = json.loads(f.read_text(encoding="utf-8"))
            h = pd.DataFrame(log["history"])
            ax.plot(h["epoch"], h["val_mae"], color=col, ls=ls, lw=1.2, alpha=0.8, label=None if labeled else lab)
            labeled = True
            ax.plot(log["best_epoch"], log["best_val_mae"], "o", color=col, ms=4)
    ax.set_xlabel("epocha")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("validačná MAE (min, sep–okt)")
    ax.set_title("Priebeh tréningu (3 seedy, bod = najlepšia epocha)")
    ax.legend(fontsize=9)
    save(fig, "C6_priebeh_treningu")


def main() -> None:
    for f in (fig_horizon, fig_oversmoothing, fig_weather, fig_airports, fig_example, fig_training):
        f()


if __name__ == "__main__":
    main()
