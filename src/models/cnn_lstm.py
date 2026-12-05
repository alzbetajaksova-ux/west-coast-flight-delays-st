"""CNN-LSTM na mriežke 17 × 9 (osoba D, Keras): CNN zakóduje každú hodinu, LSTM spracuje 24 h.

    python -m src.models.cnn_lstm tune
    python -m src.models.cnn_lstm train --variant E1 E2 --split main Q1 Q2 Q3 Q4 --seeds 42 43 44
    python -m src.models.cnn_lstm bias      # prečo modely podhodnocujú vrcholy (strata, lr)

Predikcie -> results/preds, behy -> results/tables/modely/cnnlstm_runs.csv, cnnlstm_tuning.csv, cnnlstm_bias.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")   # musí byť pred importom keras

import argparse
import itertools
import sys
import time

import keras
import numpy as np
import pandas as pd
from keras import layers

from src.data.config import load_config, path
from src.data.grid import GridDataset
from src.evaluation.metrics import save_predictions


# ========== model
# CNN-LSTM: najskôr priestor (CNN na každej hodinovej mape), potom čas (LSTM).
#
# TimeDistributed(Conv2D -> pooling) × depth -> sploštenie -> Dense (vektor hodiny) -> LSTM -> H × 6.
# Výstup má tvar [S, H, 6, 1], aby sa maska platných hodín dala zadať ako sample_weight [S, H, 6].

def build_model(L: int, rows: int, cols: int, channels: int, n_h: int = 3, n_nodes: int = 6,
                depth: int = 2, filters: int = 32, latent: int = 64, units: int = 64,
                dropout: float = 0.2, lr: float = 1e-3, loss: str = "huber") -> keras.Model:
    """loss: "huber" (δ = 1 na normalizovanom cieli ≈ σ_y) alebo "mae" (L1 ako TGCN) – krok 6, bias."""
    x = inp = keras.Input((L, rows, cols, channels))
    for d in range(depth):
        x = layers.TimeDistributed(layers.Conv2D(filters * 2 ** d, 3, padding="same", activation="relu"))(x)
        x = layers.TimeDistributed(layers.MaxPooling2D(2))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.TimeDistributed(layers.Dense(latent, activation="relu"))(x)
    x = layers.LSTM(units)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(n_h * n_nodes)(x)
    model = keras.Model(inp, layers.Reshape((n_h, n_nodes, 1))(x), name="cnn_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(lr, clipnorm=1.0),
        # strata iba z platných hodín: súčet (strata × maska) / súčet masky
        loss={"huber": keras.losses.Huber, "mae": keras.losses.MeanAbsoluteError}[loss](
            reduction="mean_with_sample_weight"),
        weighted_metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


# ========== tréning (train)
# Tréning CNN-LSTM a uloženie predikcií na teste.
#
#     python -m src.models.cnn_lstm train --variant E1 E2 --split main --seeds 42 43 44
#
# Výstupy: results/preds/preds_cnnlstm_<variant>[_<zmeny>]_<split>_s<seed>.npz (formát kontraktu, minúty;
#          rovnaká schéma ako preds_<model>_<variant>_<split>_s<seed>.npz u TGCN, ktorú číta src.evaluation.run)
#          results/tables/modely/cnnlstm_runs.csv (parametre, čas tréningu, validačná MAE)
# Test sa použije iba na uloženie predikcií; epochu vyberá validačná MAE.

DEFAULTS = dict(L=24, depth=2, filters=32, latent=64, units=64, dropout=0.2, lr=1e-3, loss="huber")


class Batches(keras.utils.PyDataset):
    """Dávky okien z mriežky (channels_last); okná sa skladajú až pri čítaní kvôli pamäti."""

    def __init__(self, ds: GridDataset, batch: int = 64, shuffle: bool = False, seed: int = 0):
        super().__init__()
        self.ds, self.batch, self.shuffle = ds, batch, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(ds))
        self.offs = np.arange(-ds.L + 1, 1)
        self.on_epoch_end()

    def __len__(self) -> int:
        return -(-len(self.ds) // self.batch)

    def __getitem__(self, i: int):
        ds = self.ds
        t0 = ds.t0[self.order[i * self.batch:(i + 1) * self.batch]]
        x = np.moveaxis(ds.X_grid[t0[:, None] + self.offs], 2, -1)
        tt = t0[:, None] + ds.H
        y = (ds.Y[tt] - ds.y_mu) / ds.y_sigma
        return x, y[..., None].astype(np.float32), ds.M[tt].astype(np.float32)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.order)


def run_name(variant: str, hp: dict) -> str:
    changed = [f"{k}{v}" for k, v in hp.items() if v != DEFAULTS[k]]
    return "_".join([variant, *changed])


def train_one(variant: str, split: str, seed: int, hp: dict, epochs: int, batch: int,
              save_test: bool = True) -> dict:
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    parts = {p: GridDataset(variant, L=hp["L"], split=split, part=p, normalize_y=True)
             for p in ("train", "val")}
    tr = parts["train"]
    _, C, R, Cc = tr.X_grid.shape
    model = build_model(rows=R, cols=Cc, channels=C, n_h=len(tr.H), n_nodes=tr.Y.shape[1], **hp)

    t = time.time()
    hist = model.fit(
        Batches(tr, batch, shuffle=True, seed=seed), validation_data=Batches(parts["val"], 256),
        epochs=epochs, verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping("val_mae", mode="min", patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_mae", mode="min", factor=0.5, patience=3),
        ],
    ).history
    secs = time.time() - t

    name = f"cnnlstm_{run_name(variant, hp)}_{split}_s{seed}"
    if save_test:
        te = GridDataset(variant, L=hp["L"], split=split, part="test", normalize_y=True)
        pred = te.inverse_y(model.predict(Batches(te, 256), verbose=0)[..., 0])
        tt = te.t0[:, None] + te.H
        save_predictions(path("preds") / f"preds_{name}.npz", te.Y[tt], pred, te.M[tt], te.C[tt], te.t0, te.H)
    best = int(np.argmin(hist["val_mae"]))
    # chyba na validácii v minútach (model s najlepšou validačnou MAE): bias, medián, podiel nadhodnotení
    va = parts["val"]
    vt = va.t0[:, None] + va.H
    e = (va.inverse_y(model.predict(Batches(va, 256), verbose=0)[..., 0]) - va.Y[vt])[va.M[vt] > 0]
    row = dict(run=name, variant=variant, split=split, seed=seed, **hp, params=model.count_params(),
               epochs=len(hist["val_mae"]), best_epoch=best + 1, train_s=round(secs, 1),
               train_mae_min=hist["mae"][best] * tr.y_sigma, val_mae_min=hist["val_mae"][best] * tr.y_sigma,
               val_bias=float(e.mean()), val_median_err=float(np.median(e)), val_over=float((e > 0).mean()))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def log_runs(rows: list[dict], file: str = "cnnlstm_runs.csv") -> None:
    out = path("model_tables") / file
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("run", keep="last")
    df.to_csv(out, index=False)


def main_train() -> None:
    seed = load_config()["seed"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["E1", "E2"], choices=["E1", "E2"])
    ap.add_argument("--split", nargs="+", default=["main"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[seed, seed + 1, seed + 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    hp = {k: getattr(a, k) for k in DEFAULTS}
    for split in a.split:
        for variant in a.variant:
            for s in a.seeds:
                log_runs([train_one(variant, split, s, hp, a.epochs, a.batch)])


# ========== ladenie hyperparametrov (tune)
# Ladenie CNN-LSTM: 12 konfigurácií × {E1, E2} na hlavnom rozdelení, 1 seed, výber podľa validačnej MAE.
#
# Test sa nečíta. Prvá konfigurácia sú predvolené hodnoty, ostatných 11 je náhodný výber s pevným
# seedom. L = 24 sa neladí (spoločné pre všetky modely). Hotové behy sa pri opätovnom spustení preskočia.
#
#     python -m src.models.cnn_lstm tune

N_CONFIGS = 12
TUNING_FILE = "cnnlstm_tuning.csv"
SPACE = dict(depth=[1, 2, 3], filters=[16, 32], latent=[32, 64, 128], dropout=[0.2, 0.4], lr=[1e-3, 3e-4])


def configs(seed: int) -> list[dict]:
    grid = [dict(DEFAULTS, **dict(zip(SPACE, v)), units=v[2])   # units = latent
            for v in itertools.product(*SPACE.values())]
    rest = [c for c in grid if c != DEFAULTS]
    pick = np.random.default_rng(seed).choice(len(rest), N_CONFIGS - 1, replace=False)
    return [dict(DEFAULTS)] + [rest[i] for i in pick]


def main_tune() -> None:
    seed = load_config()["seed"]
    out = path("model_tables") / TUNING_FILE
    for hp in configs(seed):
        for variant in ("E1", "E2"):
            done = set(pd.read_csv(out)["run"]) if out.exists() else set()
            if f"cnnlstm_{run_name(variant, hp)}_main_s{seed}" not in done:
                log_runs([train_one(variant, "main", seed, hp, epochs=60, batch=64, save_test=False)], TUNING_FILE)
    print(pd.read_csv(out).sort_values(["variant", "val_mae_min"]).to_string())


# ========== podhodnocovanie vrcholov: strata a lr (bias)
# Krok 6: prečo neurónové modely podhodnocujú meškanie – vplyv straty a learning rate na validácii.
#
#     python -m src.models.cnn_lstm bias
#
# Tri behy CNN-LSTM E1 (seed 42, hlavné rozdelenie, test sa nečíta): predvolená konfigurácia (Huber),
# strata MAE (L1 ako TGCN) a lr 3·10⁻⁴. Výstup results/tables/modely/cnnlstm_bias.csv: validačná MAE, bias,
# medián chyby a podiel nadhodnotených hodín. Hotové behy sa pri opätovnom spustení preskočia.

BIAS_FILE = "cnnlstm_bias.csv"
BIAS_VARIANTS = [dict(DEFAULTS), dict(DEFAULTS, loss="mae"), dict(DEFAULTS, lr=3e-4)]


def main_bias() -> None:
    seed = load_config()["seed"]
    out = path("model_tables") / BIAS_FILE
    for hp in BIAS_VARIANTS:
        done = set(pd.read_csv(out)["run"]) if out.exists() else set()
        if f"cnnlstm_{run_name('E1', hp)}_main_s{seed}" not in done:
            log_runs([train_one("E1", "main", seed, hp, epochs=60, batch=64, save_test=False)], BIAS_FILE)
    cols = ["run", "loss", "lr", "best_epoch", "val_mae_min", "val_bias", "val_median_err", "val_over"]
    print(pd.read_csv(out)[cols].round(3).to_string(index=False))


def main() -> None:
    cmds = {"train": main_train, "tune": main_tune, "bias": main_bias}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(f"použitie: python -m src.models.cnn_lstm {{{'|'.join(cmds)}}} [voľby]")
    cmds[sys.argv.pop(1)]()


if __name__ == "__main__":
    main()
