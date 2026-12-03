"""Porovnanie všetkých modelov s uloženými predikciami na teste (bez tréningu).

    py -m src.models.cnn_lstm.compare

Načíta results/preds_<model>[_s<seed>]_<split>.npz, overí, že všetky modely majú rovnaké testovacie
okná, a uloží do results/tables/D/:
  D_porovnanie.csv         MAE (priemer a sd cez seedy), RMSE, bias po horizontoch
  D_porovnanie_pocasie.csv MAE po horizontoch × kategóriách počasia (+ počet hodín)
  D_porovnanie_letiska.csv MAE po horizontoch × letiskách
  D_rozdiely.csv           rozdiel MAE (model − VARX, E2 − E1) s 95 % blokovým bootstrapom po dňoch

Vyhodnotenie „main“ je hlavný test, „folds“ sú spojené testy Q1–Q4. Pri modeloch s viacerými seedmi
sa chyby najskôr spriemerujú cez seedy (priemerná chyba, nie chyba priemernej predikcie).
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

from src.baselines.evaluate import load_predictions
from src.data.config import NODES, load_config, path

EVALS = {"main": ["main"], "folds": ["Q1", "Q2", "Q3", "Q4"]}
REFERENCE = "linear_varx"
PAIRS = [("cnnlstm_E2", "cnnlstm_E1")]   # okrem model − VARX
SEED = re.compile(r"_s\d+$")


def find_models(split: str) -> dict[str, list]:
    """{model: [súbory po seedoch]} pre jedno rozdelenie."""
    out = defaultdict(list)
    for f in sorted(path("results").glob(f"preds_*_{split}.npz")):
        out[SEED.sub("", f.stem[len("preds_"):-len(split) - 1])].append(f)
    return dict(out)


def load_eval(splits: list[str]) -> tuple[dict, dict]:
    """Referenčné pole (y_true, mask, …) a {model: chyby [seed, S, H, 6]} spojené cez rozdelenia."""
    per = [find_models(s) for s in splits]
    models = sorted(set.intersection(*(set(m) for m in per)))
    ref = load_predictions([m[REFERENCE][0] for m in per])
    errors = {}
    for model in models:
        n = {len(m[model]) for m in per}
        assert len(n) == 1, (model, n)
        seeds = []
        for i in range(n.pop()):
            p = load_predictions([m[model][i] for m in per])
            for k in ("mask", "weather_cat", "t0", "horizons"):
                assert np.array_equal(p[k], ref[k]), (model, k)
            assert np.allclose(p["y_true"] * p["mask"], ref["y_true"] * ref["mask"], atol=1e-3), model
            assert np.isfinite(p["y_pred"][p["mask"] > 0]).all(), model
            seeds.append(p["y_pred"] - ref["y_true"])
        errors[model] = np.stack(seeds)
    return ref, errors


def _groups(ref: dict):
    """(skupina, hodnota, maska [S, H, 6]) pre všetko, kategórie počasia a letiská."""
    M = ref["mask"] > 0
    yield "vsetko", "", M
    for c, name in enumerate(load_config()["weather_categories"]):
        yield "pocasie", name, M & (ref["weather_cat"] == c)
    for j, name in enumerate(NODES):
        k = np.zeros_like(M)
        k[..., j] = True
        yield "letisko", name, M & k


def metrics(ev: str, ref: dict, errors: dict) -> pd.DataFrame:
    rows = []
    for group, value, k in _groups(ref):
        for h, H in enumerate(ref["horizons"]):
            kh = k[:, h]
            if not kh.any():
                continue
            for model, e in errors.items():
                eh = e[:, :, h][:, kh]                      # [seed, n]
                mae = np.abs(eh).mean(1)
                rows.append(dict(eval=ev, group=group, value=value, horizon=int(H), model=model,
                                 seeds=len(e), n=int(kh.sum()), MAE=mae.mean(),
                                 MAE_sd=mae.std(ddof=1) if len(e) > 1 else np.nan,
                                 RMSE=np.sqrt((eh ** 2).mean(1)).mean(), bias=eh.mean()))
    return pd.DataFrame(rows)


def differences(ev: str, ref: dict, errors: dict, reps: int, ci: float) -> pd.DataFrame:
    """Rozdiel MAE a − b s intervalom z blokového bootstrapu po dňoch (dni podľa t0)."""
    days, inv = np.unique(np.asarray(ref["t0"]) // 24, return_inverse=True)
    W = np.random.default_rng(0).multinomial(len(days), np.full(len(days), 1 / len(days)), reps)
    absm = {m: np.abs(e).mean(0) for m, e in errors.items()}
    pairs = [(m, REFERENCE) for m in errors if m != REFERENCE] + [p for p in PAIRS if set(p) <= set(errors)]
    rows = []
    for group, value, k in _groups(ref):
        if group == "letisko":
            continue
        for h, H in enumerate(ref["horizons"]):
            cnt = np.bincount(inv, k[:, h].sum(1), len(days))
            if not cnt.sum():
                continue
            den = W @ cnt
            den = np.where(den == 0, np.nan, den)
            for a, b in pairs:
                num = np.bincount(inv, ((absm[a] - absm[b]) * k)[:, h].sum(1), len(days))
                lo, hi = np.nanquantile((W @ num) / den, [(1 - ci) / 2, (1 + ci) / 2])
                rows.append(dict(eval=ev, group=group, value=value, horizon=int(H), model=a, minus=b,
                                 n=int(cnt.sum()), diff_MAE=num.sum() / cnt.sum(), ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()["eval"]
    out = path("results") / "tables" / "D"
    out.mkdir(parents=True, exist_ok=True)
    m, d = [], []
    for ev, splits in EVALS.items():
        ref, errors = load_eval(splits)
        print(ev, len(ref["t0"]), "okien:", {k: len(v) for k, v in errors.items()})
        m.append(metrics(ev, ref, errors))
        d.append(differences(ev, ref, errors, cfg["bootstrap_reps"], cfg["ci"]))
    m, d = pd.concat(m), pd.concat(d)
    cols = ["eval", "horizon", "model", "seeds", "n", "MAE", "MAE_sd", "RMSE", "bias"]
    m[m.group == "vsetko"][cols].to_csv(out / "D_porovnanie.csv", index=False)
    for g, file in (("pocasie", "D_porovnanie_pocasie.csv"), ("letisko", "D_porovnanie_letiska.csv")):
        m[m.group == g].pivot_table(index=["eval", "value", "horizon", "n"], columns="model", values="MAE",
                                    sort=False).reset_index().rename(columns={"value": g}).to_csv(out / file, index=False)
    d.to_csv(out / "D_rozdiely.csv", index=False)
    pd.set_option("display.width", 200)
    print(m[m.group == "vsetko"].pivot_table(index=["eval", "model"], columns="horizon", values="MAE").round(2))


if __name__ == "__main__":
    main()
