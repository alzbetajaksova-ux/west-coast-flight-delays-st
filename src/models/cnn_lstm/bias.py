"""Krok 6: prečo neurónové modely podhodnocujú meškanie – vplyv straty a learning rate na validácii.

    py -m src.models.cnn_lstm.bias

Tri behy CNN-LSTM E1 (seed 42, hlavné rozdelenie, test sa nečíta): predvolená konfigurácia (Huber),
strata MAE (L1 ako TGCN) a lr 3·10⁻⁴. Výstup results/tables/D/cnnlstm_bias.csv: validačná MAE, bias,
medián chyby a podiel nadhodnotených hodín. Hotové behy sa pri opätovnom spustení preskočia.
"""
from __future__ import annotations

import pandas as pd

from src.data.config import load_config, path
from src.models.cnn_lstm.train import DEFAULTS, log_runs, run_name, train_one

FILE = "cnnlstm_bias.csv"
VARIANTS = [dict(DEFAULTS), dict(DEFAULTS, loss="mae"), dict(DEFAULTS, lr=3e-4)]


def main() -> None:
    seed = load_config()["seed"]
    out = path("results") / "tables" / "D" / FILE
    for hp in VARIANTS:
        done = set(pd.read_csv(out)["run"]) if out.exists() else set()
        if f"cnnlstm_{run_name('E1', hp)}_main_s{seed}" not in done:
            log_runs([train_one("E1", "main", seed, hp, epochs=60, batch=64, save_test=False)], FILE)
    cols = ["run", "loss", "lr", "best_epoch", "val_mae_min", "val_bias", "val_median_err", "val_over"]
    print(pd.read_csv(out)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
