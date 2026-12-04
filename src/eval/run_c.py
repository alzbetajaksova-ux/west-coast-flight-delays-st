"""Tabuľky kapitoly C z dostupných predikcií (results/preds_*.npz).

    python -m src.eval.run_c                 # hlavné rozdelenie
    python -m src.eval.run_c --split folds   # Q1–Q4 spolu (hodnotenie po počasí vrátane snehu)

Model s viacerými behmi (preds_tgcn_<adj>_<split>_s<seed>.npz) sa hodnotí dvakrát:
  * priemer a sm. odchýlka MAE cez seedy (stabilita tréningu),
  * predikcia spriemerovaná cez seedy (ensemble) – tá ide do párových testov (DM, bootstrap).

Výstup do results/tables/C/:
  C_<split>_by_horizon.csv, C_<split>_by_weather.csv, C_<split>_by_airport.csv   metriky + n + 95 % CI
  C_<split>_seeds.csv                                                          MAE po seedoch (priemer ± sd)
  C_<split>_<rodina>_H2_matice.csv   flights vs. dist / chain                   (hypotéza H2 od B)
  C_<split>_<rodina>_H3_ablacia.csv  graf vs. A = I po počasí                    (H3)
  C_<split>_<rodina>_H4_SFO_dazd.csv LAX/SAN v hodinách s dažďom v SFO          (H4)
  C_<split>_skip_vs_tgcn.csv         TGCNSkip vs. TGCN pri rovnakej matici
  (<rodina> = tgcn | tgcnskip)
  C_<split>_vs_baseline.csv   každý model vs. linear_varx po horizontoch
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data.config import path
from src.eval.compare import (align, average_seeds, cell_mask, compare_table, load, paired_bootstrap, pairwise_table,
                              tables_dir, weather_at)

BASELINES = ["linear_varx", "seasonal_ar1", "persistence"]
FOLDS = ["Q1", "Q2", "Q3", "Q4"]
RAIN = ["Dážď slabý", "Dážď stredný/silný"]
# Iba finálne modely s predvolenými hyperparametrami. Behy z ladenia alebo experimentov
# (napr. cnnlstm_E1_L48) majú v názve zmenené parametre a do porovnania nepatria – iné L by
# zmenilo testovacie okná všetkých modelov.
MODEL_NAME = re.compile(r"(tgcn|tgcnskip)_(chain|dist|flights|identity)|(cnnlstm|convlstm)_(E1|E2)")


def discover(split: str) -> dict[str, dict[int, list]]:
    """{ 'tgcn_flights': {seed: [súbory pre split/foldy]} } pre finálne modely C a D (MODEL_NAME)."""
    res = path("results")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="main", choices=["main", "folds"])
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()
    parts = FOLDS if a.split == "folds" else ["main"]
    T = tables_dir()
    tag = f"C_{a.split}"

    runs = discover(a.split)
    if not runs:
        raise SystemExit("Žiadne predikcie modelov C pre " + a.split)
    models = {b: load([path("results") / f"preds_{b}_{p}.npz" for p in parts]) for b in BASELINES}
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

    for by, fn in [(("horizon",), "by_horizon"), (("horizon", "weather_cat"), "by_weather"),
                   (("horizon", "airport"), "by_airport")]:
        df = compare_table(models, by=by, reps=a.reps)
        df.round(3).to_csv(T / f"{tag}_{fn}.csv", index=False)
        if fn == "by_horizon":
            print(df[["model", "horizon", "n", "MAE", "MAE_lo", "MAE_hi", "RMSE"]].round(2).to_string(index=False))

    c_models = [m for m in models if m not in BASELINES]
    pairs = [(m, "linear_varx") for m in c_models]
    pairwise_table(models, pairs=pairs, by=("horizon",), reps=a.reps).round(4).to_csv(
        T / f"{tag}_vs_baseline.csv", index=False)

    for fam in ("tgcn", "tgcnskip"):
        tg = {m.removeprefix(fam + "_"): m for m in c_models if m.startswith(fam + "_")}
        hypotheses(models, tg, f"{tag}_{fam}", a.reps)
    # skip vs. štandard pri rovnakej matici (prínos vlastnej cesty uzla)
    pairs = [(f"tgcnskip_{g}", f"tgcn_{g}") for g in ("flights", "dist", "chain", "identity")
             if f"tgcnskip_{g}" in models and f"tgcn_{g}" in models]
    if pairs:
        df = pairwise_table(models, pairs=pairs, by=("horizon",), reps=a.reps)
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

if __name__ == "__main__":
    main()
