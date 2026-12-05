"""ConvLSTM na mriežke 17 × 9 (osoba C, Keras).

    python -m src.models.convlstm tune --variant E1          # GPU, cez notebooks/convlstm_gpu.ipynb
    python -m src.models.convlstm train --tuned --split main Q1 Q2 Q3 Q4

Predikcie -> results/preds, behy a ladenie -> results/tables/modely/convlstm_runs.csv, convlstm_tuning.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")   # musí byť pred importom keras

import argparse
import itertools
import json
import sys
import time

import keras
import numpy as np
import pandas as pd
from keras import layers, ops

from src.data.config import load_config, path
from src.data.grid import GridDataset
from src.evaluation.metrics import save_predictions
from src.models.cnn_lstm import Batches


# ========== model
# ConvLSTM: priestor a čas naraz – konvolúcia je priamo v bránach LSTM, stav je mapa [17, 9, filters].
#
# ConvLSTM2D(return_sequences=True) × (depth − 1) -> ConvLSTM2D (posledný krok) -> Dropout
# -> Conv2D(H, 1×1) = mapa predikcií [17, 9, H] -> výber 6 buniek letísk (grid_index.json) -> [H, 6].
#
# Jadro 5 × 5 má dosah 2 bunky na vrstvu, dve vrstvy teda 4 bunky v jednom časovom kroku. SFO (11, 2)
# a LAX (15, 6) sú práve 4 bunky od seba, takže sa „vidia“ už v rámci jednej hodiny; ďalej sa informácia
# šíri cez skrytý stav (konvolúcia aj na H).
# Výstup má tvar [S, H, 6, 1] ako CNN-LSTM, aby sa maska platných hodín dala zadať ako sample_weight.

class AirportCells(layers.Layer):
    """[B, R, C, H] -> [B, H, N, 1]: hodnoty v bunkách letísk (riadok·C + stĺpec v sploštenej mape)."""

    def __init__(self, flat_idx, **kw):
        super().__init__(**kw)
        self.flat_idx = [int(i) for i in flat_idx]

    def call(self, x):
        B, R, C, H = ops.shape(x)
        flat = ops.reshape(x, (-1, R * C, H))
        cells = ops.take(flat, np.asarray(self.flat_idx), axis=1)       # [B, N, H]
        return ops.expand_dims(ops.transpose(cells, (0, 2, 1)), -1)      # [B, H, N, 1]

    def get_config(self):
        return {**super().get_config(), "flat_idx": self.flat_idx}


def build_model(L: int, rows: int, cols: int, channels: int, cells: list[tuple[int, int]], n_h: int = 3,
                depth: int = 2, filters: int = 32, kernel: int = 5, dropout: float = 0.2,
                lr: float = 1e-3) -> keras.Model:
    x = inp = keras.Input((L, rows, cols, channels))
    for d in range(depth):
        x = layers.ConvLSTM2D(filters, kernel, padding="same", return_sequences=d < depth - 1)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv2D(n_h, 1)(x)                                         # [B, R, C, H]
    out = AirportCells([r * cols + c for r, c in cells])(x)
    model = keras.Model(inp, out, name="convlstm")
    model.compile(
        optimizer=keras.optimizers.Adam(lr, clipnorm=1.0),
        # strata iba z platných hodín: súčet (strata × maska) / súčet masky – rovnako ako CNN-LSTM (D)
        loss=keras.losses.Huber(reduction="mean_with_sample_weight"),
        weighted_metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


# ========== tréning (train)
# Tréning ConvLSTM a uloženie predikcií na teste.
#
#     python -m src.models.convlstm train --variant E1 E2 --split main --seeds 42 43 44
#     python -m src.models.convlstm train --split main Q1 Q2 Q3 Q4        # celý experiment (30 behov)
#
# Vstup: GridDataset("E1" | "E2") od D – mriežka 17 × 9, E1 = tie isté príznaky ako TGCN v bunkách
# letísk, E2 = E1 + počasie zo staníc v okolí. Dávky skladá `Batches` z CNN-LSTM (rovnaký postup ako D).
#
# Výstupy: results/preds/preds_convlstm_<variant>_<split>_s<seed>.npz (bez hyperparametrov v názve – src.evaluation.run ho
#          nájde sám; hyperparametre sú v tabuľke), results/tables/modely/convlstm_runs.csv.
# Postup ako CNN-LSTM: cieľ normalizovaný, Huber s maskou, Adam + orezanie gradientu, skoré zastavenie
# podľa validačnej MAE (patience 8, najlepšie váhy), ReduceLROnPlateau. Test sa použije iba na uloženie.

DEFAULTS = dict(L=24, depth=2, filters=32, kernel=5, dropout=0.2, lr=1e-3)


def airport_cells() -> list[tuple[int, int]]:
    g = json.loads((path("processed") / "grid_index.json").read_text(encoding="utf-8"))
    return [tuple(g["cells"][n]) for n in g["nodes"]]


def run_name(variant: str, hp: dict) -> str:
    changed = [f"{k}{v}" for k, v in hp.items() if v != DEFAULTS[k]]
    return "_".join([variant, *changed])


def train_one(variant: str, split: str, seed: int, hp: dict, epochs: int = 60, batch: int = 64,
              save_test: bool = True) -> dict:
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tr, va = (GridDataset(variant, L=hp["L"], split=split, part=p, normalize_y=True) for p in ("train", "val"))
    _, C, R, Cc = tr.X_grid.shape
    model = build_model(rows=R, cols=Cc, channels=C, cells=airport_cells(), n_h=len(tr.H), **hp)

    t = time.time()
    hist = model.fit(
        Batches(tr, batch, shuffle=True, seed=seed), validation_data=Batches(va, 256),
        epochs=epochs, verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping("val_mae", mode="min", patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_mae", mode="min", factor=0.5, patience=3),
        ],
    ).history
    secs = time.time() - t

    name = f"convlstm_{run_name(variant, hp)}_{split}_s{seed}"
    if save_test:
        te = GridDataset(variant, L=hp["L"], split=split, part="test", normalize_y=True)
        pred = te.inverse_y(model.predict(Batches(te, 256), verbose=0)[..., 0])
        tt = te.t0[:, None] + te.H
        save_predictions(path("preds") / f"preds_convlstm_{variant}_{split}_s{seed}.npz",
                         te.Y[tt], pred, te.M[tt], te.C[tt], te.t0, te.H)
    best = int(np.argmin(hist["val_mae"]))
    row = dict(run=name, variant=variant, split=split, seed=seed, **hp, params=model.count_params(),
               epochs=len(hist["val_mae"]), best_epoch=best + 1, train_s=round(secs, 1),
               train_mae_min=hist["mae"][best] * tr.y_sigma, val_mae_min=hist["val_mae"][best] * tr.y_sigma)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def log_runs(rows: list[dict], file: str = "convlstm_runs.csv") -> None:
    out = path("model_tables") / file
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("run", keep="last")
    df.to_csv(out, index=False)


def main_train() -> None:
    import torch
    print('torch', torch.__version__, '| GPU:', torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
    seed = load_config()["seed"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["E1", "E2"], choices=["E1", "E2"])
    ap.add_argument("--split", nargs="+", default=["main"], choices=["main", "Q1", "Q2", "Q3", "Q4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[seed, seed + 1, seed + 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--tuned", action="store_true",
                    help="hyperparametre pre každý variant z najlepšieho riadku convlstm_tuning.csv (val MAE)")
    ap.add_argument("--redo", action="store_true", help="pretrénovať aj behy, ktoré už majú predikcie")
    a = ap.parse_args()
    hp = {k: getattr(a, k) for k in DEFAULTS}
    for split in a.split:
        for variant in a.variant:
            hp_v = best_hp(variant) if a.tuned else hp
            for s in a.seeds:
                if not a.redo and (path("preds") / f"preds_convlstm_{variant}_{split}_s{s}.npz").exists():
                    print(f"preskočené (hotové): convlstm_{variant}_{split}_s{s}", flush=True)
                    continue
                log_runs([train_one(variant, split, s, hp_v, a.epochs, a.batch)])


def best_hp(variant: str) -> dict:
    df = pd.read_csv(path("model_tables") / "convlstm_tuning.csv")
    row = df[df["variant"] == variant].sort_values("val_mae_min").iloc[0]
    hp = {k: type(DEFAULTS[k])(row[k]) for k in DEFAULTS}
    print(f"{variant}: hyperparametre z ladenia {row['run']} (val MAE {row['val_mae_min']:.3f}): {hp}", flush=True)
    return hp


# ========== ladenie hyperparametrov (tune)
# Ladenie ConvLSTM s rovnakým rozpočtom ako CNN-LSTM (D): 12 konfigurácií × {E1, E2}, hlavné rozdelenie,
# 1 seed, výber podľa validačnej MAE. Test sa nečíta (save_test=False).
#
# Prvá konfigurácia sú predvolené hodnoty (2 × ConvLSTM2D(32, 5 × 5), dropout 0,2, lr 1e-3), ostatných 11
# je náhodný výber z mriežky s pevným seedom – rovnaký postup ako src/models/cnn_lstm/tune.py.
# L = 24 sa neladí (spoločné pre všetky modely). Hotové behy sa pri opätovnom spustení preskočia.
#
#     python -m src.models.convlstm tune                 # results/tables/modely/convlstm_tuning.csv
#     python -m src.models.convlstm tune --variant E1

N_CONFIGS = 12
TUNING_FILE = "convlstm_tuning.csv"
SPACE = dict(depth=[1, 2], filters=[16, 32, 64], kernel=[3, 5], dropout=[0.2, 0.4], lr=[1e-3, 3e-4])


def configs(seed: int) -> list[dict]:
    grid = [dict(DEFAULTS, **dict(zip(SPACE, v))) for v in itertools.product(*SPACE.values())]
    rest = [c for c in grid if c != DEFAULTS]
    pick = np.random.default_rng(seed).choice(len(rest), N_CONFIGS - 1, replace=False)
    return [dict(DEFAULTS)] + [rest[i] for i in pick]


def main_tune() -> None:
    import torch
    print('torch', torch.__version__, '| GPU:', torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
    seed = load_config()["seed"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["E1", "E2"], choices=["E1", "E2"])
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    out = path("model_tables") / TUNING_FILE
    for hp in configs(seed):
        for variant in a.variant:
            done = set(pd.read_csv(out)["run"]) if out.exists() else set()
            if f"convlstm_{run_name(variant, hp)}_main_s{seed}" not in done:
                log_runs([train_one(variant, "main", seed, hp, epochs=a.epochs, batch=64, save_test=False)], TUNING_FILE)
    df = pd.read_csv(out).sort_values(["variant", "val_mae_min"])
    print(df.round(4).to_string(index=False))
    for v, g in df.groupby("variant"):
        print(f"{v}: najlepšia {g.iloc[0]['run']} (val MAE {g.iloc[0]['val_mae_min']:.3f})")


def main() -> None:
    cmds = {"train": main_train, "tune": main_tune}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(f"použitie: python -m src.models.convlstm {{{'|'.join(cmds)}}} [voľby]")
    cmds[sys.argv.pop(1)]()


if __name__ == "__main__":
    main()
