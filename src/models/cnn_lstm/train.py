"""Tréning CNN-LSTM a uloženie predikcií na teste.

    py -m src.models.cnn_lstm.train --variant E1 E2 --split main --seeds 42 43 44

Výstupy: results/preds_cnnlstm_<variant>[_<zmeny>]_<split>_s<seed>.npz (formát kontraktu, minúty;
         rovnaká schéma ako preds_<model>_<variant>_<split>_s<seed>.npz u TGCN, ktorú číta src.eval.run_c)
         results/tables/D/cnnlstm_runs.csv (parametre, čas tréningu, validačná MAE)
Test sa použije iba na uloženie predikcií; epochu vyberá validačná MAE.
"""
from __future__ import annotations

import argparse
import time

from src.models.cnn_lstm.model import build_model  # nastaví KERAS_BACKEND pred importom keras

import keras
import numpy as np
import pandas as pd

from src.baselines.evaluate import save_predictions
from src.data.config import load_config, path
from src.grid.grid_dataset import GridDataset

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
        save_predictions(path("results") / f"preds_{name}.npz", te.Y[tt], pred, te.M[tt], te.C[tt], te.t0, te.H)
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
    out = path("results") / "tables" / "D" / file
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("run", keep="last")
    df.to_csv(out, index=False)


def main() -> None:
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


if __name__ == "__main__":
    main()
