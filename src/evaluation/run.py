"""Hodnotenie a porovnanie všetkých modelov z hotových predikcií (results/preds) – jeden príkaz.

    python -m src.evaluation.run        # ~1 min

1. TGCN (C): hlavný test a foldy Q1–Q4 -> C_<split>_*.csv (metriky, seedy, H2–H4, skip vs. TGCN, vs. baseline)
2. obrázky C2 (oversmoothing) a C5 (príklad dažďa v SFO)
3. porovnanie troch modelov s VARX (D) -> D_porovnanie*.csv, D_rozdiely*.csv, D_modely.csv
4. obrázky D1 (MAE podľa horizontu) a D2 (MAE podľa počasia)

Model s viacerými behmi (preds_<model>_<split>_s<seed>.npz) sa hodnotí dvakrát: priemer a sm. odchýlka
MAE cez seedy (stabilita) a predikcia spriemerovaná cez seedy (ensemble) pre párové testy (DM, bootstrap).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from src.analysis.common import CAT_COLORS, CATS, NODES, plt  # spoločný štýl obrázkov
from src.data.config import path
from src.data.graph import load_adj
from src.evaluation.metrics import (align, average_seeds, cell_mask, compare_table, figures_dir, load,
                                    paired_bootstrap, pairwise_table, tables_dir, weather_at)


# ========== 1. TGCN: tabuľky C
# Tabuľky kapitoly C z dostupných predikcií (results/preds/preds_*.npz).
#
#     main_tgcn("main")     # hlavné rozdelenie
#     main_tgcn("folds")    # Q1–Q4 spolu (hodnotenie po počasí vrátane snehu)
#
# Model s viacerými behmi (preds_tgcn_<adj>_<split>_s<seed>.npz) sa hodnotí dvakrát:
#   * priemer a sm. odchýlka MAE cez seedy (stabilita tréningu),
#   * predikcia spriemerovaná cez seedy (ensemble) – tá ide do párových testov (DM, bootstrap).
#
# Výstup do results/tables/modely/:
#   C_<split>_by_horizon.csv, C_<split>_by_weather.csv   metriky + n + 95 % CI
#   C_<split>_seeds.csv                                                          MAE po seedoch (priemer ± sd)
#   C_<split>_<rodina>_H2_matice.csv   flights vs. dist / chain                   (hypotéza H2 od B)
#   C_<split>_<rodina>_H3_ablacia.csv  graf vs. A = I po počasí                    (H3)
#   C_<split>_<rodina>_H4_SFO_dazd.csv LAX/SAN v hodinách s dažďom v SFO          (H4)
#   C_<split>_skip_vs_tgcn.csv         TGCNSkip vs. TGCN pri rovnakej matici
#   (<rodina> = tgcn | tgcnskip)
#   C_<split>_vs_baseline.csv   každý model vs. linear_varx po horizontoch

BASELINES = ["linear_varx", "seasonal_ar1", "persistence"]
FOLDS = ["Q1", "Q2", "Q3", "Q4"]
RAIN = ["Dážď slabý", "Dážď stredný/silný"]
# Iba finálne modely s predvolenými hyperparametrami. Behy z ladenia alebo experimentov
# (napr. cnnlstm_E1_L48) majú v názve zmenené parametre a do porovnania nepatria – iné L by
# zmenilo testovacie okná všetkých modelov.
MODEL_NAME = re.compile(r"(tgcn|tgcnskip)_(chain|dist|flights|identity)|(cnnlstm|convlstm)_(E1|E2)")


def discover(split: str) -> dict[str, dict[int, list]]:
    """{ 'tgcn_flights': {seed: [súbory pre split/foldy]} } pre finálne modely C a D (MODEL_NAME)."""
    res = path("preds")
    parts = FOLDS if split == "folds" else [split]
    found: dict[str, dict[int, dict]] = defaultdict(lambda: defaultdict(dict))
    skipped = set()
    for f in res.glob("preds_*_s*.npz"):
        m = re.match(r"preds_(.+)_(main|Q[1-4])_s(\d+)\.npz$", f.name)
        if not m or m.group(2) not in parts:
            continue
        if not MODEL_NAME.fullmatch(m.group(1)):
            skipped.add(m.group(1))
            continue
        found[m.group(1)][int(m.group(3))][m.group(2)] = f
    if skipped:
        print(f"vynechané (nie finálny model): {sorted(skipped)}")
    out = {}
    for name, seeds in found.items():
        full = {s: [d[p] for p in parts] for s, d in seeds.items() if all(p in d for p in parts)}
        if full:
            out[name] = full
    return out


def check_same_windows(models: dict) -> None:
    """Všetky modely musia mať rovnaké testovacie okná (t0). align() by inak potichu orezal
    test všetkých modelov na prienik – radšej skončiť s chybou."""
    names = list(models)
    ref = np.asarray(models[names[0]]["t0"])
    bad = [n for n in names[1:] if not np.array_equal(np.asarray(models[n]["t0"]), ref)]
    if bad:
        raise SystemExit(f"Iné testovacie okná (t0) ako {names[0]}: {bad} – iné L, H alebo rozdelenie?")


def main_tgcn(split: str = "main", reps: int | None = None) -> None:
    parts = FOLDS if split == "folds" else ["main"]
    T = tables_dir()
    tag = f"C_{split}"

    runs = discover(split)
    if not runs:
        raise SystemExit("Žiadne predikcie modelov C pre " + split)
    models = {b: load([path("preds") / f"preds_{b}_{p}.npz" for p in parts]) for b in BASELINES}
    seed_rows = []
    for name, seeds in sorted(runs.items()):
        per_seed = {s: load(files) for s, files in seeds.items()}
        models[name] = average_seeds(list(per_seed.values())) if len(per_seed) > 1 else next(iter(per_seed.values()))
        for s, p in per_seed.items():
            for k, h in enumerate(p["horizons"]):
                ok = p["mask"][:, k] > 0
                seed_rows.append(dict(model=name, seed=s, horizon=int(h),
                                      MAE=float(np.abs(p["y_pred"] - p["y_true"])[:, k][ok].mean())))
    check_same_windows(models)
    sd = pd.DataFrame(seed_rows)
    if not sd.empty:
        sd.groupby(["model", "horizon"])["MAE"].agg(["mean", "std", "count"]).round(3).to_csv(T / f"{tag}_seeds.csv")
    print(f"modely: {list(models)}  (seedy: { {k: sorted(v) for k, v in runs.items()} })")

    for by, fn in [(("horizon",), "by_horizon"), (("horizon", "weather_cat"), "by_weather")]:
        df = compare_table(models, by=by, reps=reps)
        df.round(3).to_csv(T / f"{tag}_{fn}.csv", index=False)
        if fn == "by_horizon":
            print(df[["model", "horizon", "n", "MAE", "MAE_lo", "MAE_hi", "RMSE"]].round(2).to_string(index=False))

    c_models = [m for m in models if m not in BASELINES]
    pairs = [(m, "linear_varx") for m in c_models]
    pairwise_table(models, pairs=pairs, by=("horizon",), reps=reps).round(4).to_csv(
        T / f"{tag}_vs_baseline.csv", index=False)

    for fam in ("tgcn", "tgcnskip"):
        tg = {m.removeprefix(fam + "_"): m for m in c_models if m.startswith(fam + "_")}
        hypotheses(models, tg, f"{tag}_{fam}", reps)
    # skip vs. štandard pri rovnakej matici (prínos vlastnej cesty uzla)
    pairs = [(f"tgcnskip_{g}", f"tgcn_{g}") for g in ("flights", "dist", "chain", "identity")
             if f"tgcnskip_{g}" in models and f"tgcn_{g}" in models]
    if pairs:
        df = pairwise_table(models, pairs=pairs, by=("horizon",), reps=reps)
        df.round(4).to_csv(T / f"{tag}_skip_vs_tgcn.csv", index=False)
        print("\nSkip vs. štandard (záporné = skip lepší):\n",
              df[["horizon", "A", "B", "dMAE", "dMAE_lo", "dMAE_hi", "p_dm"]].round(3).to_string(index=False))


def hypotheses(models: dict, tg: dict, tag: str, reps) -> None:
    """H2–H4 od B pre jednu rodinu modelov (tg: {matica: názov modelu})."""
    T = tables_dir()
    if "flights" in tg:
        h2 = [(tg["flights"], tg[o]) for o in ("dist", "chain") if o in tg]
        if h2:
            df = pairwise_table(models, pairs=h2, by=("horizon",), reps=reps)
            df.round(4).to_csv(T / f"{tag}_H2_matice.csv", index=False)
            print(f"\n[{tag}] H2 (záporné dMAE = flights lepší):\n",
                  df[["horizon", "A", "B", "dMAE", "dMAE_lo", "dMAE_hi", "p_dm"]].round(3).to_string(index=False))
    if "identity" not in tg:
        return
    h3 = [(tg[g], tg["identity"]) for g in ("flights", "dist", "chain") if g in tg]
    if not h3:
        return
    df = pairwise_table(models, pairs=h3, by=("horizon",), reps=reps)
    print(f"\n[{tag}] H3 celkovo (záporné dMAE = graf pomáha):\n",
          df[["horizon", "A", "dMAE", "dMAE_lo", "dMAE_hi", "p_boot", "p_dm"]].round(3).to_string(index=False))
    df = pairwise_table(models, pairs=h3, by=("horizon", "weather_cat"), reps=reps)
    df.round(4).to_csv(T / f"{tag}_H3_ablacia.csv", index=False)
    print(f"\n[{tag}] H3 po počasí:\n", df[["horizon", "weather_cat", "A", "n", "dMAE", "dMAE_lo", "dMAE_hi",
                                              "p_boot"]].round(3).to_string(index=False))
    rows = []
    for A, B in h3:
        pa, pb = align(models[A], models[B])          # rovnaké t0 v oboch, inak by sel nesedel
        ex = weather_at(pb, "SFO", RAIN)
        for h in pb["horizons"]:
            for apt in ("LAX", "SAN"):
                sel = cell_mask(pb, horizon=int(h), airport=apt, extra=ex)
                rows.append(dict(A=A, B=B, horizon=int(h), airport=apt,
                                 **paired_bootstrap(pa, pb, sel, reps=reps)))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(T / f"{tag}_H4_SFO_dazd.csv", index=False)
    print(f"\n[{tag}] H4 (LAX/SAN pri daždi v SFO, záporné = graf pomáha):\n",
          df[["A", "horizon", "airport", "n", "diff", "lo", "hi", "p_boot"]].round(3).to_string(index=False))


# ========== 2. obrázky C2, C5
# Obrázky kapitoly 3 (osoba C) -> results/figures/modely/.
#
#     figures_tgcn()
#
# Predpoklad: predikcie v results/preds/ (TGCN behy + baseline od A) a tabuľky z main_tgcn()
# (hlavné rozdelenie aj --split folds). Štýl grafov a farby kategórií sú prevzaté od A
# (src/analysis/temporal/common.py), aby kapitoly vyzerali jednotne.
#
#   C2_oversmoothing.png         váha vlastného uzla v GCN, prínos grafu (vs. A = I), prínos skip cesty
#   C5_priklad_sfo.png           skutočné vs. predikované meškanie v SFO počas dažďa (h = 1 a h = 3,
#                                TGCN, TGCNSkip, ConvLSTM, CNN-LSTM, VARX)

RES, TAB, FIG = path("preds"), tables_dir(), figures_dir()
SEEDS = (42, 43, 44)
FOLDS = ["Q1", "Q2", "Q3", "Q4"]
ADJS = ["flights", "dist", "chain"]

STYLE = {  # popis, farba a štýl čiary každého modelu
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


# ---------------------------------------------------------------------------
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


def figures_tgcn() -> None:
    fig_oversmoothing()
    fig_example()


# ========== 3. porovnanie troch modelov: tabuľky D
# Porovnanie troch modelov (TGCNSkip, ConvLSTM, CNN-LSTM) a baseline.
#
#     compare_models()
#
# Tenký obal nad spoločným hodnotením src/evaluation/metrics.py: predikcie hľadá ako main_tgcn
# (results/preds/preds_<model>_<variant>_<split>_s<seed>.npz) a počíta rovnakým kódom, takže čísla sedia
# s tabuľkami C. Viac seedov -> predikcia spriemerovaná cez seedy (ensemble); tá ide do MAE/RMSE,
# intervalov a testov. MAE jednotlivých seedov je iba stabilita tréningu (MAE_seed_mean ± MAE_seed_sd).
#
# Výstup do results/tables/modely/ („main“ = hlavný test, „folds“ = spojené testy Q1–Q4):
#   D_porovnanie.csv          MAE a RMSE s 95 % CI, bias, stabilita cez seedy – po horizontoch
#   D_porovnanie_pocasie.csv  to isté po horizontoch × kategóriách počasia (+ počet hodín n)
#   D_rozdiely.csv            ΔMAE = A − B s 95 % blokovým bootstrapom a Diebold–Mariano,
#                             po horizontoch aj po horizontoch × počasí (záporné = A je lepší)
#   D_modely.csv              vstup, počet parametrov, epochy a čas tréningu finálnych behov
#   D_letisko_pocasie.csv     MAE s 95 % CI po letisku × počasí × horizonte (hypotéza H1)
#   D_rozdiely_letiska.csv    E2 − E1 po letiskách a horizontoch pre oba mriežkové modely (hypotéza H5)

EVALS = {"main": ["main"], "folds": FOLDS}
REFERENCE = "linear_varx"
# finálne modely troch architektúr (TGCN: najlepší variant C, jediný s foldami)
FINAL = ["tgcnskip_flights", "convlstm_E1", "convlstm_E2", "cnnlstm_E1", "cnnlstm_E2"]
PAIRS_D = [("cnnlstm_E1", "tgcnskip_flights"), ("cnnlstm_E1", "convlstm_E1"), ("convlstm_E1", "tgcnskip_flights"),
         ("cnnlstm_E2", "cnnlstm_E1"), ("convlstm_E2", "convlstm_E1")]
INFO = {   # vstup a hardvér tréningu (časy sú preto iba orientačné)
    "tgcnskip_flights": ("graf 6 uzlov × 22 príznakov", "CPU (8 jadier)"),
    "convlstm_E1": ("mriežka 17 × 9 × 23", "GPU T4 (Kaggle)"),
    "convlstm_E2": ("mriežka 17 × 9 × 32", "GPU T4 (Kaggle)"),
    "cnnlstm_E1": ("mriežka 17 × 9 × 23", "GPU RTX 4050 (notebook)"),
    "cnnlstm_E2": ("mriežka 17 × 9 × 32", "GPU RTX 4050 (notebook)"),
}


def load_models(ev: str) -> tuple[dict, pd.DataFrame]:
    """{model: predikcie} (neurónové modely ako ensemble cez seedy) a MAE po seedoch."""
    parts = EVALS[ev]
    models = {b: load([path("preds") / f"preds_{b}_{p}.npz" for p in parts]) for b in BASELINES}
    runs = discover(ev)
    missing = [m for m in FINAL if m not in runs]
    if missing:
        raise SystemExit(f"{ev}: chýbajú predikcie {missing}")
    rows = []
    for name in FINAL:
        per_seed = {s: load(files) for s, files in runs[name].items()}
        models[name] = average_seeds(list(per_seed.values()))
        for s, p in per_seed.items():
            for k, h in enumerate(p["horizons"]):
                ok = p["mask"][:, k] > 0
                rows.append(dict(model=name, seed=s, horizon=int(h),
                                 MAE=float(np.abs(p["y_pred"] - p["y_true"])[:, k][ok].mean())))
    check_same_windows(models)
    return models, pd.DataFrame(rows)


def model_info() -> pd.DataFrame:
    """Parametre a čas tréningu finálnych behov (hlavné rozdelenie + foldy, 3 seedy)."""
    final = r"_(?:main|Q[1-4])_s\d+$"
    runs = []
    for file in ("convlstm_runs.csv", "cnnlstm_runs.csv"):
        df = pd.read_csv(path("model_tables") / file)
        df["model"] = df["run"].str.extract(r"^((?:convlstm|cnnlstm)_E[12])")[0]
        runs.append(df[df["run"].str.contains(final)][["model", "params", "epochs", "best_epoch", "train_s"]])
    logs = []
    for f in sorted((path("logs")).glob("tgcnskip_flights_*_s*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        logs.append(dict(model="tgcnskip_flights", params=j["n_params"], epochs=j["epochs_run"],
                         best_epoch=j["best_epoch"] + 1, train_s=j["train_time_s"]))
    df = pd.concat(runs + [pd.DataFrame(logs)], ignore_index=True)
    out = df.groupby("model").agg(params=("params", "max"), runs=("params", "size"),
                                  epochs_median=("epochs", "median"), best_epoch_median=("best_epoch", "median"),
                                  train_min_median=("train_s", lambda s: s.median() / 60)).reindex(FINAL)
    out.insert(0, "vstup", [INFO[m][0] for m in out.index])
    out["hardver"] = [INFO[m][1] for m in out.index]
    return out.reset_index()


def compare_models() -> None:
    out = path("model_tables")
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("horizon", "weather_cat", "diff", "h1", "h5")}
    for ev in EVALS:
        models, seeds = load_models(ev)
        print(ev, "modely:", list(models))
        st = seeds.groupby(["model", "horizon"])["MAE"].agg(MAE_seed_mean="mean", MAE_seed_sd="std",
                                                            seeds="count").reset_index()
        for key, by in (("horizon", ("horizon",)), ("weather_cat", ("horizon", "weather_cat"))):
            t = compare_table(models, by=by)
            if key == "horizon":
                t = t.merge(st, on=["model", "horizon"], how="left")
            tables[key].append(t.assign(eval=ev))
        pairs = [(m, REFERENCE) for m in FINAL] + PAIRS_D
        for by in (("horizon",), ("horizon", "weather_cat")):
            tables["diff"].append(pairwise_table(models, pairs=pairs, by=by).assign(eval=ev))
        h1 = compare_table(models, by=("horizon", "airport", "weather_cat"))
        tables["h1"].append(h1[h1["n"] > 0].assign(eval=ev))
        e2 = [p for p in PAIRS_D if p[0].endswith("_E2")]
        tables["h5"].append(pairwise_table(models, pairs=e2, by=("horizon", "airport")).assign(eval=ev))

    first = lambda df: df[["eval"] + [c for c in df.columns if c != "eval"]]  # noqa: E731
    files = {"horizon": "D_porovnanie.csv", "weather_cat": "D_porovnanie_pocasie.csv",
             "diff": "D_rozdiely.csv",
             "h1": "D_letisko_pocasie.csv", "h5": "D_rozdiely_letiska.csv"}
    for key, file in files.items():
        first(pd.concat(tables[key], ignore_index=True)).round(4).to_csv(out / file, index=False)
    info = model_info()
    info.round(2).to_csv(out / "D_modely.csv", index=False)

    pd.set_option("display.width", 220)
    s = pd.concat(tables["horizon"])
    print(s.pivot_table(index=["eval", "model"], columns="horizon", values="MAE", sort=False).round(2))
    print(info.round(2).to_string(index=False))


# ========== 4. obrázky D1, D2
# Obrázky kapitoly 4: porovnanie troch modelov s VARX z tabuliek compare_models().
#
#     figures_models()      # po compare_models() -> results/figures/modely/D1_*.png, D2_*.png
#
# D1 – MAE podľa horizontu (hlavný test | foldy Q1–Q4), 95 % CI.
# D2 – MAE podľa počasia v cieľovej hodine, foldy, h = 1 a h = 6, 95 % CI.
# Farby modelov sú rovnaké ako na obrázkoch kapitoly 3 (figures_tgcn).

TAB_D = path("model_tables")
FIG_D = path("model_figures")

# (popis, farba, značka) – farby ako pri obrázkoch C
MODELS = {
    "linear_varx": ("lineárny VARX", "#1f5fa8", "s"),
    "tgcnskip_flights": ("TGCNSkip flights", "#c0392b", "o"),
    "convlstm_E1": ("ConvLSTM E1", "#e69f00", "D"),
    "cnnlstm_E1": ("CNN-LSTM E1", "#009e73", "^"),
}
CATS_D = ["Jasno", "Dážď slabý", "Hmla", "Dážď stredný/silný", "Sneh"]
INK = "#333333"


def _errbar(ax, x, d, col, mk, lab):
    ax.errorbar(x, d["MAE"], yerr=[d["MAE"] - d["MAE_lo"], d["MAE_hi"] - d["MAE"]], color=col, marker=mk,
                ms=6, lw=2, capsize=3, elinewidth=1.2, label=lab, zorder=3)


def fig_horizon(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ev, title in zip(axes, ["main", "folds"], ["Hlavný test (nov–dec 2018)", "Foldy Q1–Q4 spolu (celý rok)"]):
        ends = []
        for i, (m, (lab, col, mk)) in enumerate(MODELS.items()):
            d = df[(df["eval"] == ev) & (df["model"] == m)].sort_values("horizon")
            _errbar(ax, d["horizon"] + (i - 1.5) * 0.12, d, col, mk, lab)
            ends.append([d["MAE"].iloc[-1], lab])
        # priame popisy iba pri h = 6, vpravo od intervalov; blízke hodnoty sa odsunú, aby sa neprekrývali
        ends.sort()
        ys = [e[0] for e in ends]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + 0.13)
        for (v, lab), y in zip(ends, ys):
            ax.text(6.42, y, f"{v:.2f}".replace(".", ",") + f"  {lab.replace('lineárny ', '').split()[0]}", va="center", fontsize=8,
                    color=INK)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks([1, 3, 6], ["h = 1", "h = 3", "h = 6"])
        ax.set_xlim(0.4, 8.3)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MAE (min), 95 % CI")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.5, -0.02, "priemer predikcií 3 seedov; interval = blokový bootstrap po dňoch", ha="center",
             fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(FIG_D / "D1_mae_podla_horizontu.png")
    plt.close(fig)


def fig_weather(df: pd.DataFrame) -> None:
    df = df[df["eval"] == "folds"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, h in zip(axes, [1, 6]):
        for i, (m, (lab, col, mk)) in enumerate(MODELS.items()):
            d = df[(df["model"] == m) & (df["horizon"] == h)].set_index("weather_cat").loc[CATS_D].reset_index()
            y = pd.Series(range(len(CATS_D))) + (i - 1.5) * 0.17
            ax.errorbar(d["MAE"], y, xerr=[d["MAE"] - d["MAE_lo"], d["MAE_hi"] - d["MAE"]], color=col, marker=mk,
                        ms=6, lw=0, elinewidth=1.4, capsize=2.5, label=lab, zorder=3)
        ax.set_title(f"h = {h}", loc="left", fontweight="bold")
        ax.set_xlabel("MAE (min), 95 % CI")
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    n = df[(df["model"] == "linear_varx") & (df["horizon"] == 1)].set_index("weather_cat")["n"]
    axes[0].set_yticks(range(len(CATS_D)), [f"{c}\n(n = {n[c]:,})".replace(",", " ") for c in CATS_D])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("MAE podľa počasia v cieľovej hodine – foldy Q1–Q4 spolu", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_D / "D2_mae_podla_pocasia.png")
    plt.close(fig)


def figures_models() -> None:
    FIG_D.mkdir(parents=True, exist_ok=True)
    fig_horizon(pd.read_csv(TAB_D / "D_porovnanie.csv"))
    fig_weather(pd.read_csv(TAB_D / "D_porovnanie_pocasie.csv"))
    print("obrázky ->", FIG_D)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=None, help="počet bootstrap opakovaní (predvolene z config.yaml)")
    reps = ap.parse_args().reps
    main_tgcn("main", reps)
    main_tgcn("folds", reps)
    figures_tgcn()
    compare_models()
    figures_models()


if __name__ == "__main__":
    main()
