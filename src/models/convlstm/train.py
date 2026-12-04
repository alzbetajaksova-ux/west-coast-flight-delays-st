"""Tréning ConvLSTM a uloženie predikcií na teste.

    python -m src.models.convlstm.train --variant E1 E2 --split main --seeds 42 43 44
    python -m src.models.convlstm.train --split main Q1 Q2 Q3 Q4        # celý experiment (30 behov)

Vstup: GridDataset("E1" | "E2") od D – mriežka 17 × 9, E1 = tie isté príznaky ako TGCN v bunkách
letísk, E2 = E1 + počasie zo staníc v okolí. Dávky skladá `Batches` z CNN-LSTM (rovnaký postup ako D).

Výstupy: results/preds_convlstm_<variant>_<split>_s<seed>.npz (bez hyperparametrov v názve – run_c ho
         nájde sám; hyperparametre sú v tabuľke), results/tables/C/convlstm_runs.csv.
Postup ako CNN-LSTM: cieľ normalizovaný, Huber s maskou, Adam + orezanie gradientu, skoré zastavenie
podľa validačnej MAE (patience 8, najlepšie váhy), ReduceLROnPlateau. Test sa použije iba na uloženie.
"""
from __future__ import annotations

import argparse
import json
import time

from src.models.convlstm.model import build_model  # nastaví KERAS_BACKEND pred importom keras

import keras
import numpy as np
import pandas as pd

from src.baselines.evaluate import save_predictions
from src.data.config import load_config, path
from src.grid.grid_dataset import GridDataset
from src.models.cnn_lstm.train import Batches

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
        save_predictions(path("results") / f"preds_convlstm_{variant}_{split}_s{seed}.npz",
                         te.Y[tt], pred, te.M[tt], te.C[tt], te.t0, te.H)
    best = int(np.argmin(hist["val_mae"]))
    row = dict(run=name, variant=variant, split=split, seed=seed, **hp, params=model.count_params(),
               epochs=len(hist["val_mae"]), best_epoch=best + 1, train_s=round(secs, 1),
               train_mae_min=hist["mae"][best] * tr.y_sigma, val_mae_min=hist["val_mae"][best] * tr.y_sigma)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def log_runs(rows: list[dict], file: str = "convlstm_runs.csv") -> None:
    out = path("results") / "tables" / "C" / file
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("run", keep="last")
    df.to_csv(out, index=False)


def main() -> None:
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
                if not a.redo and (path("results") / f"preds_convlstm_{variant}_{split}_s{s}.npz").exists():
                    print(f"preskočené (hotové): convlstm_{variant}_{split}_s{s}", flush=True)
                    continue
                log_runs([train_one(variant, split, s, hp_v, a.epochs, a.batch)])


def best_hp(variant: str) -> dict:
    df = pd.read_csv(path("results") / "tables" / "C" / "convlstm_tuning.csv")
    row = df[df["variant"] == variant].sort_values("val_mae_min").iloc[0]
    hp = {k: type(DEFAULTS[k])(row[k]) for k in DEFAULTS}
    print(f"{variant}: hyperparametre z ladenia {row['run']} (val MAE {row['val_mae_min']:.3f}): {hp}", flush=True)
    return hp


if __name__ == "__main__":
    main()
