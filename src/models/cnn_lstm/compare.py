"""Porovnanie troch modelov (TGCNSkip, ConvLSTM, CNN-LSTM) a baseline – krok 7, kapitola 4.

    py -m src.models.cnn_lstm.compare

Tenký obal nad spoločným hodnotením src/eval/ (osoba C): predikcie hľadá ako src.eval.run_c
(results/preds_<model>_<variant>_<split>_s<seed>.npz) a počíta rovnakým kódom, takže čísla sedia
s tabuľkami C. Viac seedov -> predikcia spriemerovaná cez seedy (ensemble); tá ide do MAE/RMSE,
intervalov a testov. MAE jednotlivých seedov je iba stabilita tréningu (MAE_seed_mean ± MAE_seed_sd).

Výstup do results/tables/D/ („main“ = hlavný test, „folds“ = spojené testy Q1–Q4):
  D_porovnanie.csv          MAE a RMSE s 95 % CI, bias, stabilita cez seedy – po horizontoch
  D_porovnanie_pocasie.csv  to isté po horizontoch × kategóriách počasia (+ počet hodín n)
  D_porovnanie_letiska.csv  to isté po horizontoch × letiskách
  D_rozdiely.csv            ΔMAE = A − B s 95 % blokovým bootstrapom a Diebold–Mariano,
                            po horizontoch aj po horizontoch × počasí (záporné = A je lepší)
  D_modely.csv              vstup, počet parametrov, epochy a čas tréningu finálnych behov
  D_letisko_pocasie.csv     MAE s 95 % CI po letisku × počasí × horizonte (hypotéza H1)
  D_rozdiely_letiska.csv    E2 − E1 po letiskách a horizontoch pre oba mriežkové modely (hypotéza H5)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.config import path
from src.eval.compare import average_seeds, compare_table, load, pairwise_table
from src.eval.run_c import BASELINES, FOLDS, check_same_windows, discover

EVALS = {"main": ["main"], "folds": FOLDS}
REFERENCE = "linear_varx"
# finálne modely troch architektúr (TGCN: najlepší variant C, jediný s foldami)
FINAL = ["tgcnskip_flights", "convlstm_E1", "convlstm_E2", "cnnlstm_E1", "cnnlstm_E2"]
PAIRS = [("cnnlstm_E1", "tgcnskip_flights"), ("cnnlstm_E1", "convlstm_E1"), ("convlstm_E1", "tgcnskip_flights"),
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
    models = {b: load([path("results") / f"preds_{b}_{p}.npz" for p in parts]) for b in BASELINES}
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
    for file in ("C/convlstm_runs.csv", "D/cnnlstm_runs.csv"):
        df = pd.read_csv(path("results") / "tables" / file)
        df["model"] = df["run"].str.extract(r"^((?:convlstm|cnnlstm)_E[12])")[0]
        runs.append(df[df["run"].str.contains(final)][["model", "params", "epochs", "best_epoch", "train_s"]])
    logs = []
    for f in sorted((path("results") / "logs" / "C").glob("tgcnskip_flights_*_s*.json")):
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


def main() -> None:
    out = path("results") / "tables" / "D"
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("horizon", "weather_cat", "airport", "diff", "h1", "h5")}
    for ev in EVALS:
        models, seeds = load_models(ev)
        print(ev, "modely:", list(models))
        st = seeds.groupby(["model", "horizon"])["MAE"].agg(MAE_seed_mean="mean", MAE_seed_sd="std",
                                                            seeds="count").reset_index()
        for key, by in (("horizon", ("horizon",)), ("weather_cat", ("horizon", "weather_cat")),
                        ("airport", ("horizon", "airport"))):
            t = compare_table(models, by=by)
            if key == "horizon":
                t = t.merge(st, on=["model", "horizon"], how="left")
            tables[key].append(t.assign(eval=ev))
        pairs = [(m, REFERENCE) for m in FINAL] + PAIRS
        for by in (("horizon",), ("horizon", "weather_cat")):
            tables["diff"].append(pairwise_table(models, pairs=pairs, by=by).assign(eval=ev))
        h1 = compare_table(models, by=("horizon", "airport", "weather_cat"))
        tables["h1"].append(h1[h1["n"] > 0].assign(eval=ev))
        e2 = [p for p in PAIRS if p[0].endswith("_E2")]
        tables["h5"].append(pairwise_table(models, pairs=e2, by=("horizon", "airport")).assign(eval=ev))

    first = lambda df: df[["eval"] + [c for c in df.columns if c != "eval"]]  # noqa: E731
    files = {"horizon": "D_porovnanie.csv", "weather_cat": "D_porovnanie_pocasie.csv",
             "airport": "D_porovnanie_letiska.csv", "diff": "D_rozdiely.csv",
             "h1": "D_letisko_pocasie.csv", "h5": "D_rozdiely_letiska.csv"}
    for key, file in files.items():
        first(pd.concat(tables[key], ignore_index=True)).round(4).to_csv(out / file, index=False)
    info = model_info()
    info.round(2).to_csv(out / "D_modely.csv", index=False)

    pd.set_option("display.width", 220)
    s = pd.concat(tables["horizon"])
    print(s.pivot_table(index=["eval", "model"], columns="horizon", values="MAE", sort=False).round(2))
    print(info.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
