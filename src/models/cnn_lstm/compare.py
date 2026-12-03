"""Porovnanie CNN-LSTM s baseline modelmi – tenký obal nad spoločným hodnotením src/eval/ (osoba C).

    py -m src.models.cnn_lstm.compare

Predikcie hľadá rovnako ako src.eval.run_c (results/preds_<model>_<variant>_<split>_s<seed>.npz) a
počíta rovnakým kódom (src/eval/compare.py), takže čísla sú priamo porovnateľné s tabuľkami C:
  * viac seedov -> predikcia spriemerovaná cez seedy (ensemble); tá ide do MAE/RMSE, intervalov a testov,
  * MAE jednotlivých seedov sa uvádza iba ako stabilita tréningu (MAE_seed_mean ± MAE_seed_sd).

Výstup do results/tables/D/ („main“ = hlavný test, „folds“ = spojené testy Q1–Q4):
  D_porovnanie.csv         MAE (+ 95 % CI), RMSE, bias, stabilita cez seedy po horizontoch
  D_porovnanie_pocasie.csv MAE po horizontoch × kategóriách počasia (+ počet hodín)
  D_porovnanie_letiska.csv MAE po horizontoch × letiskách
  D_rozdiely.csv           ΔMAE (model − VARX, E2 − E1) s 95 % blokovým bootstrapom a Diebold–Mariano
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.config import path
from src.eval.compare import average_seeds, compare_table, load, pairwise_table
from src.eval.run_c import BASELINES, FOLDS, check_same_windows, discover

EVALS = {"main": ["main"], "folds": FOLDS}
REFERENCE = "linear_varx"
PREFIX = "cnnlstm_"
PAIRS = [("cnnlstm_E2", "cnnlstm_E1")]   # okrem model − VARX


def load_models(ev: str) -> tuple[dict, pd.DataFrame]:
    """{model: predikcie} (CNN-LSTM ako ensemble cez seedy) a MAE po seedoch."""
    parts = EVALS[ev]
    models = {b: load([path("results") / f"preds_{b}_{p}.npz" for p in parts]) for b in BASELINES}
    rows = []
    for name, seeds in sorted(discover(ev).items()):
        if not name.startswith(PREFIX):
            continue
        per_seed = {s: load(files) for s, files in seeds.items()}
        models[name] = average_seeds(list(per_seed.values()))
        for s, p in per_seed.items():
            for k, h in enumerate(p["horizons"]):
                ok = p["mask"][:, k] > 0
                rows.append(dict(model=name, seed=s, horizon=int(h),
                                 MAE=float(np.abs(p["y_pred"] - p["y_true"])[:, k][ok].mean())))
    check_same_windows(models)
    return models, pd.DataFrame(rows, columns=["model", "seed", "horizon", "MAE"])


def main() -> None:
    out = path("results") / "tables" / "D"
    out.mkdir(parents=True, exist_ok=True)
    summary, weather, airports, diffs = [], [], [], []
    for ev in EVALS:
        models, seeds = load_models(ev)
        print(ev, "modely:", list(models))
        if not any(m.startswith(PREFIX) for m in models):
            print(f"  {ev}: žiadne predikcie CNN-LSTM – preskočené")
            continue
        t = compare_table(models, by=("horizon",))
        st = seeds.groupby(["model", "horizon"])["MAE"].agg(MAE_seed_mean="mean", MAE_seed_sd="std",
                                                            seeds="count").reset_index()
        summary.append(t.merge(st, on=["model", "horizon"], how="left").assign(eval=ev))
        for by, acc in ((("horizon", "weather_cat"), weather), (("horizon", "airport"), airports)):
            df = compare_table(models, by=by)
            acc.append(df.pivot_table(index=list(by) + ["n"], columns="model", values="MAE", sort=False)
                       .reset_index().assign(eval=ev))
        pairs = [(m, REFERENCE) for m in models if m.startswith(PREFIX)]
        pairs += [p for p in PAIRS if set(p) <= set(models)]
        for by in (("horizon",), ("horizon", "weather_cat")):
            diffs.append(pairwise_table(models, pairs=pairs, by=by).assign(eval=ev))

    if not summary:
        raise SystemExit("Žiadne predikcie CNN-LSTM (results/preds_cnnlstm_<E1|E2>_<split>_s<seed>.npz).")
    first = lambda df: df[["eval"] + [c for c in df.columns if c != "eval"]]  # noqa: E731
    summary = first(pd.concat(summary, ignore_index=True))
    summary.round(4).to_csv(out / "D_porovnanie.csv", index=False)
    first(pd.concat(weather, ignore_index=True)).rename(columns={"weather_cat": "pocasie"}).round(4).to_csv(
        out / "D_porovnanie_pocasie.csv", index=False)
    first(pd.concat(airports, ignore_index=True)).rename(columns={"airport": "letisko"}).round(4).to_csv(
        out / "D_porovnanie_letiska.csv", index=False)
    first(pd.concat(diffs, ignore_index=True)).round(4).to_csv(out / "D_rozdiely.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.pivot_table(index=["eval", "model"], columns="horizon", values="MAE", sort=False).round(2))


if __name__ == "__main__":
    main()
