"""Tréning TGCN a uloženie predikcií na teste.

    python -m src.models.tgcn.train --adj flights --split main --seeds 42
    python -m src.models.tgcn.train --adj all --split all --seeds 42 43 44     # celý experiment
    python -m src.models.tgcn.train --adj flights --skip                       # variant TGCNSkip

--adj   chain | dist | flights | identity (ablácia A = I) | all
--split main | Q1 | Q2 | Q3 | Q4 | all

Výstupy:
  results/preds_tgcn_<adj>_<split>_s<seed>.npz   formát dátového kontraktu (save_predictions)
                                                  (--skip: model „tgcnskip“ namiesto „tgcn“)
  results/logs/C/tgcn_<adj>_<split>_s<seed>.json  hyperparametre, priebeh, najlepšia epocha, čas, počet parametrov

Postup (rovnaký pre všetky varianty, aby boli porovnateľné):
  * vstup: WindowDataset(mode="graph"), príznaky normalizované μ, σ z tréningu daného rozdelenia,
  * cieľ normalizovaný (normalize_y=True), strata = maskovaná L1 (MAE) iba na platných hodinách,
  * Adam + weight decay, orezanie gradientu, skoré zastavenie podľa MAE (min) na validácii,
  * na teste model s najlepšou validačnou MAE, predikcie späť v minútach.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from src.data.config import path
from src.data.window_dataset import WindowDataset
from src.eval.compare import save_predictions
from src.graph.adjacency import load_adj
from src.models.tgcn.model import TGCNForecaster, n_params

ADJS = ["chain", "dist", "flights", "identity"]
SPLITS = ["main", "Q1", "Q2", "Q3", "Q4"]
DEFAULTS = dict(hidden=32, emb_dim=4, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch=64,
                epochs=60, patience=8, clip=1.0)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensors(ds: WindowDataset) -> dict:
    a = ds.as_arrays()
    return {"x": torch.from_numpy(a["x"]), "y": torch.from_numpy(a["y"]), "m": torch.from_numpy(a["mask"]),
            "c": a["weather_cat"], "t0": a["t0"]}


def masked_l1(pred, y, m):
    return (torch.abs(pred - y) * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).numpy()


def train_one(adj_name: str, split: str, seed: int, hp: dict, verbose: bool = True, skip: bool = False,
              save_test: bool = True) -> dict:
    """save_test=False (ladenie): test sa nepredikuje ani neukladá, log ide do results/logs/C/tuning/."""
    set_seed(seed)
    kw = dict(mode="graph", split=split, normalize_y=True)
    tr, va = (WindowDataset(part=p, **kw) for p in ("train", "val"))
    T, V = _tensors(tr), _tensors(va)
    H = tr.H

    model = TGCNForecaster(n_features=T["x"].shape[-1], adj=load_adj(adj_name), n_horizons=len(H),
                           hidden=hp["hidden"], emb_dim=hp["emb_dim"], dropout=hp["dropout"], skip=skip)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, hp["patience"] // 3))
    g = torch.Generator().manual_seed(seed)

    best, best_state, best_ep, wait, hist = np.inf, None, -1, 0, []
    t_start = time.time()
    for ep in range(hp["epochs"]):
        model.train()
        perm = torch.randperm(len(T["x"]), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            loss = masked_l1(model(T["x"][idx]), T["y"][idx], T["m"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["clip"])
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        pv = va.inverse_y(predict(model, V["x"]))
        yv, mv = va.inverse_y(V["y"].numpy()), V["m"].numpy() > 0
        val_mae = float(np.abs(pv - yv)[mv].mean())
        if not np.isfinite(val_mae):
            raise FloatingPointError(f"{adj_name}/{split}/s{seed}, epocha {ep}: validačná MAE = {val_mae} "
                                     f"(divergencia – skús menšie lr); hp = {hp}")
        sched.step(val_mae)
        hist.append({"epoch": ep, "train_l1_norm": tot / nb, "val_mae": val_mae})
        if verbose:
            print(f"  [{'skip/' if skip else ''}{adj_name}/{split}/s{seed}] ep {ep:2d} train {tot / nb:.4f}  val MAE {val_mae:.3f}"
                  f"  ({time.time() - t_start:.0f}s)", flush=True)
        if best_state is None or val_mae < best - 1e-4:
            best, best_ep, wait = val_mae, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    train_time = time.time() - t_start
    model.load_state_dict(best_state)

    mname = "tgcnskip" if skip else "tgcn"
    tag = f"{mname}_{adj_name}_{split}_s{seed}"
    log = dict(model=mname, adj=adj_name, split=split, seed=seed, hp=hp, n_params=n_params(model),
               best_epoch=best_ep, best_val_mae=best, train_mae_min=float(hist[best_ep]["train_l1_norm"] * np.mean(tr.y_sigma)),   # v najlepšej epoche, min
               train_time_s=round(train_time, 1), epochs_run=len(hist))
    logs = path("results") / "logs" / "C"
    if save_test:
        te = WindowDataset(part="test", **kw)
        E = _tensors(te)
        pt = te.inverse_y(predict(model, E["x"]))
        yt = te.inverse_y(E["y"].numpy())
        mt = E["m"].numpy()
        save_predictions(path("results") / f"preds_{tag}.npz", yt, pt, mt, E["c"], E["t0"], H)
        test_mae = [float(np.abs(pt - yt)[:, k][mt[:, k] > 0].mean()) for k in range(len(H))]
        log["test_mae_by_h"] = dict(zip(map(int, H), test_mae))
        msg = f"test MAE h={H.tolist()}: {[round(v, 3) for v in test_mae]}"
    else:
        # rovnaký názov ako stĺpec `run` v tgcn_tuning.csv: <model>_<matica>[_<zmenené hp>]_<split>_s<seed>
        diff = [f"{k}{hp[k]:g}" for k in DEFAULTS if hp[k] != DEFAULTS[k]]
        tag = "_".join([mname, adj_name, *diff, split, f"s{seed}"])
        logs = logs / "tuning"
        msg = "test sa nečíta (ladenie)"
    log["history"] = hist
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    print(f"{tag}: val {best:.3f} (ep {best_ep}), {msg}, {n_params(model)} param., {train_time:.0f}s", flush=True)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adj", default="flights", choices=ADJS + ["all"])
    ap.add_argument("--split", default="main", choices=SPLITS + ["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--skip", action="store_true", help="variant TGCNSkip (vlastné príznaky uzla v bránach)")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args()
    hp = {k: getattr(a, k) for k in DEFAULTS}
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for split in (SPLITS if a.split == "all" else [a.split]):
        for adj in (ADJS if a.adj == "all" else [a.adj]):
            for seed in a.seeds:
                train_one(adj, split, seed, hp, verbose=not a.quiet, skip=a.skip)


if __name__ == "__main__":
    main()
