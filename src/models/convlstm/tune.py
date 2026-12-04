"""Ladenie ConvLSTM s rovnakým rozpočtom ako CNN-LSTM (D): 12 konfigurácií × {E1, E2}, hlavné rozdelenie,
1 seed, výber podľa validačnej MAE. Test sa nečíta (save_test=False).

Prvá konfigurácia sú predvolené hodnoty (2 × ConvLSTM2D(32, 5 × 5), dropout 0,2, lr 1e-3), ostatných 11
je náhodný výber z mriežky s pevným seedom – rovnaký postup ako src/models/cnn_lstm/tune.py.
L = 24 sa neladí (spoločné pre všetky modely). Hotové behy sa pri opätovnom spustení preskočia.

    python -m src.models.convlstm.tune                 # results/tables/C/convlstm_tuning.csv
    python -m src.models.convlstm.tune --variant E1
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from src.data.config import load_config, path
from src.models.convlstm.train import DEFAULTS, log_runs, run_name, train_one

N_CONFIGS = 12
FILE = "convlstm_tuning.csv"
SPACE = dict(depth=[1, 2], filters=[16, 32, 64], kernel=[3, 5], dropout=[0.2, 0.4], lr=[1e-3, 3e-4])


def configs(seed: int) -> list[dict]:
    grid = [dict(DEFAULTS, **dict(zip(SPACE, v))) for v in itertools.product(*SPACE.values())]
    rest = [c for c in grid if c != DEFAULTS]
    pick = np.random.default_rng(seed).choice(len(rest), N_CONFIGS - 1, replace=False)
    return [dict(DEFAULTS)] + [rest[i] for i in pick]


def main() -> None:
    import torch
    print('torch', torch.__version__, '| GPU:', torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
    seed = load_config()["seed"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["E1", "E2"], choices=["E1", "E2"])
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    out = path("results") / "tables" / "C" / FILE
    for hp in configs(seed):
        for variant in a.variant:
            done = set(pd.read_csv(out)["run"]) if out.exists() else set()
            if f"convlstm_{run_name(variant, hp)}_main_s{seed}" not in done:
                log_runs([train_one(variant, "main", seed, hp, epochs=a.epochs, batch=64, save_test=False)], FILE)
    df = pd.read_csv(out).sort_values(["variant", "val_mae_min"])
    print(df.round(4).to_string(index=False))
    for v, g in df.groupby("variant"):
        print(f"{v}: najlepšia {g.iloc[0]['run']} (val MAE {g.iloc[0]['val_mae_min']:.3f})")


if __name__ == "__main__":
    main()
