"""Ladenie TGCNSkip s rovnakým rozpočtom ako CNN-LSTM (D): 12 konfigurácií, 1 seed, hlavné rozdelenie.

Mriežka hidden {16, 32, 64} × dropout {0,1; 0,3} × lr {1e-3, 3e-4} = presne 12 konfigurácií
(predvolená hidden = 32, dropout = 0,1, lr = 1e-3 je jedna z nich). Ladí sa TGCNSkip s maticou
`flights` (hlavný model C), seed 42, výber podľa validačnej MAE. Test sa nečíta (save_test=False).
Ostatné hyperparametre (emb_dim, weight decay, batch, patience, L = 24) ostávajú predvolené.
Hotové konfigurácie sa pri opätovnom spustení preskočia; --workers N spustí N procesov naraz.
Konfigurácia, ktorá diverguje (NaN), sa zapíše s val_mae_min = NaN a ladenie pokračuje ďalšou.
Log každej konfigurácie: results/logs/C/tuning/<run>.json (rovnaký názov ako stĺpec `run` v tabuľke).

    python -m src.models.tgcn.tune               # výsledok: results/tables/C/tgcn_tuning.csv
    python -m src.models.tgcn.tune --workers 3
"""
from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from src.data.config import path
from src.models.tgcn.model import TGCNForecaster  # noqa: F401  (import overí prostredie pred spustením)
from src.models.tgcn.train import DEFAULTS, train_one

SPACE = dict(hidden=[16, 32, 64], dropout=[0.1, 0.3], lr=[1e-3, 3e-4])
ADJ, SPLIT, SEED, SKIP = "flights", "main", 42, True
FILE = path("results") / "tables" / "C" / "tgcn_tuning.csv"


def configs() -> list[dict]:
    out = [dict(DEFAULTS, **dict(zip(SPACE, v))) for v in itertools.product(*SPACE.values())]
    out.sort(key=lambda c: c != DEFAULTS)           # predvolená ako prvá
    assert out[0] == DEFAULTS and len(out) == 12
    return out


def run_name(hp: dict) -> str:
    diff = [f"{k}{hp[k]:g}" for k in SPACE if hp[k] != DEFAULTS[k]]
    return "_".join(["tgcnskip", ADJ, *diff, SPLIT, f"s{SEED}"])


def _one(hp: dict) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads() // _one.workers))
    row = dict(run=run_name(hp), variant=ADJ, split=SPLIT, seed=SEED, **{k: hp[k] for k in SPACE})
    try:
        log = train_one(ADJ, SPLIT, SEED, hp, verbose=False, skip=SKIP, save_test=False)
    except FloatingPointError as e:                  # divergencia (NaN): zapíše sa ako neúspešná, ladenie pokračuje
        print(f"NEÚSPEŠNÁ: {row['run']} – {e}", flush=True)
        nan = float("nan")
        return dict(row, params=nan, epochs=nan, best_epoch=nan, train_s=nan, train_mae_min=nan, val_mae_min=nan)
    return dict(row, params=log["n_params"], epochs=log["epochs_run"], best_epoch=log["best_epoch"] + 1,
                train_s=log["train_time_s"], train_mae_min=log["train_mae_min"], val_mae_min=log["best_val_mae"])


def _init(workers: int) -> None:
    _one.workers = workers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(FILE)["run"]) if FILE.exists() else set()
    todo = [hp for hp in configs() if run_name(hp) not in done]
    print(f"{len(todo)} z 12 konfigurácií na spustenie ({a.workers} procesy)", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.workers,)) as ex:
        for row in ex.map(_one, todo):
            pd.DataFrame([row]).to_csv(FILE, mode="a", header=not FILE.exists(), index=False)
            print(f"hotové: {row['run']}  val MAE {row['val_mae_min']:.3f}", flush=True)
    df = pd.read_csv(FILE).sort_values("val_mae_min")
    print(df.round(4).to_string(index=False))
    best = df.iloc[0]
    print("\nNajlepšia:", best["run"], "| predvolená vyhrala" if best["run"] == run_name(DEFAULTS)
          else "| treba pretrénovať flights + identity × main, Q1–Q4 × 3 seedy")


if __name__ == "__main__":
    main()
