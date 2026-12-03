"""Ladenie CNN-LSTM: 12 konfigurácií × {E1, E2} na hlavnom rozdelení, 1 seed, výber podľa validačnej MAE.

Test sa nečíta. Prvá konfigurácia sú predvolené hodnoty, ostatných 11 je náhodný výber s pevným
seedom. L = 24 sa neladí (spoločné pre všetky modely). Hotové behy sa pri opätovnom spustení preskočia.

    py -m src.models.cnn_lstm.tune
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.data.config import load_config, path
from src.models.cnn_lstm.train import DEFAULTS, log_runs, run_name, train_one

N_CONFIGS = 12
FILE = "cnnlstm_tuning.csv"
SPACE = dict(depth=[1, 2, 3], filters=[16, 32], latent=[32, 64, 128], dropout=[0.2, 0.4], lr=[1e-3, 3e-4])


def configs(seed: int) -> list[dict]:
    grid = [dict(DEFAULTS, **dict(zip(SPACE, v)), units=v[2])   # units = latent
            for v in itertools.product(*SPACE.values())]
    rest = [c for c in grid if c != DEFAULTS]
    pick = np.random.default_rng(seed).choice(len(rest), N_CONFIGS - 1, replace=False)
    return [dict(DEFAULTS)] + [rest[i] for i in pick]


def main() -> None:
    seed = load_config()["seed"]
    out = path("results") / "tables" / "D" / FILE
    for hp in configs(seed):
        for variant in ("E1", "E2"):
            done = set(pd.read_csv(out)["run"]) if out.exists() else set()
            if f"cnnlstm_{run_name(variant, hp)}_main_s{seed}" not in done:
                log_runs([train_one(variant, "main", seed, hp, epochs=60, batch=64, save_test=False)], FILE)
    print(pd.read_csv(out).sort_values(["variant", "val_mae_min"]).to_string())


if __name__ == "__main__":
    main()
