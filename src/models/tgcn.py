"""TGCN a TGCNSkip na grafe 6 letísk (osoba C, PyTorch Geometric Temporal).

    python -m src.models.tgcn tune --workers 4
    python -m src.models.tgcn train --adj all --split main --seeds 42 43 44 --skip   # TGCNSkip; bez --skip TGCN
    python -m src.models.tgcn train --adj flights --split all --seeds 42 43 44 --skip   # foldy Q1–Q4

Model: TGCN bunka (GCN + GRU) na grafe adj_<chain|dist|flights|identity>. TGCNSkip pridáva k výstupu
GCN skip cestu z vlastných príznakov uzla (proti oversmoothingu). Predikcie -> results/preds,
behy -> results/tables/modely/tgcn_runs.csv, ladenie -> tgcn_tuning.csv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric_temporal.nn.recurrent import TGCN

from src.data.config import path
from src.data.dataset import WindowDataset
from src.data.graph import load_adj
from src.evaluation.metrics import save_predictions


# ========== model
# TGCN prediktor: letiská ako uzly grafu, čas cez GRU s grafovou konvolúciou v bránach.
#
# Bunka `TGCN` z PyTorch Geometric Temporal (Zhao et al., 2019) v každom kroku t:
#     Z_t = σ(W_z [GCN_z(X_t, A) ‖ H_{t-1}])          aktualizačná brána
#     R_t = σ(W_r [GCN_r(X_t, A) ‖ H_{t-1}])          resetovacia brána
#     H̃_t = tanh(W_h [GCN_h(X_t, A) ‖ R_t ⊙ H_{t-1}])
#     H_t = Z_t ⊙ H_{t-1} + (1 − Z_t) ⊙ H̃_t
# GCN(X, A) = D̂^{-1/2}(A + I)D̂^{-1/2} X Θ – každé letisko vidí svoje príznaky a vážené príznaky susedov.
# Pozn.: v tejto implementácii sa konvolúcia robí iba na vstupe X_t, skrytý stav H sa medzi uzlami
# nemieša; priestor vstupuje do stavu cez príznaky susedov v každom z L krokov.
#
# Ablácia A = I: prázdny graf (load_adj("identity")), GCN pridá iba slučky -> GCN = lineárna vrstva
# na uzle, model je 6 nezávislých GRU so zdieľanými váhami (bez priestorovej informácie).
#
# Okolo bunky:
#   * vstup: [B, L, 6, F] príznaky uzlov + naučiteľné vnorenie letiska (emb_dim) – zdieľané váhy
#     potom môžu mať rôznu citlivosť letísk (B, kap. 2.2),
#   * L krokov TGCN, posledný skrytý stav H_L [B, 6, hidden],
#   * hlava: MLP na každom uzle -> H horizontov naraz (priama viachorizontová predikcia) -> [B, H, 6].
# Dávky: B grafov sa spojí do jedného nesúvislého grafu s B·6 uzlami (štandardný trik v PyG).
#
# Variant skip=True (`TGCNSkip`, naša úprava – v správe označiť ako úpravu, nie štandardný TGCN):
#     brány dostanú navyše vlastné príznaky uzla bez konvolúcie, [GCN(X_t, A) ‖ X_t ‖ H_{t-1}].
# Dôvod: pri hustom grafe (adj_flights) normalizovaná konvolúcia D̂^{-1/2}(A+I)D̂^{-1/2} dá vlastnému
# uzlu iba ≈ 0,3–0,45 váhy a jeho signál (posledné meškanie, aktuálne počasie) sa rozriedi susedmi
# (oversmoothing). Skip cesta oddelí „čo sa deje u mňa“ od „čo sa deje u susedov“. Pri A = I je
# skip variant ekvivalentný štandardnému (len redundantný vstup).

class TGCNSkip(nn.Module):
    """TGCN bunka (rovnaké rovnice ako PyG Temporal TGCN) + vlastné príznaky uzla v bránach."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.conv = nn.ModuleDict({g: GCNConv(in_channels, out_channels) for g in "zrh"})
        self.lin = nn.ModuleDict({g: nn.Linear(2 * out_channels + in_channels, out_channels) for g in "zrh"})

    def forward(self, X, edge_index, edge_weight=None, H=None):
        if H is None:
            H = torch.zeros(X.shape[0], self.out_channels, device=X.device)
        c = {g: self.conv[g](X, edge_index, edge_weight) for g in "zrh"}
        Z = torch.sigmoid(self.lin["z"](torch.cat([c["z"], X, H], 1)))
        R = torch.sigmoid(self.lin["r"](torch.cat([c["r"], X, H], 1)))
        Ht = torch.tanh(self.lin["h"](torch.cat([c["h"], X, H * R], 1)))
        return Z * H + (1 - Z) * Ht


class TGCNForecaster(nn.Module):
    def __init__(self, n_features: int, adj: np.ndarray, n_nodes: int = 6, n_horizons: int = 3,
                 hidden: int = 32, emb_dim: int = 4, dropout: float = 0.1, skip: bool = False):
        super().__init__()
        self.n_nodes, self.n_horizons = n_nodes, n_horizons
        src, dst = np.nonzero(adj)
        self.register_buffer("edge_index", torch.tensor(np.stack([src, dst]), dtype=torch.long))
        self.register_buffer("edge_weight", torch.tensor(adj[src, dst], dtype=torch.float32))
        self.emb = nn.Embedding(n_nodes, emb_dim) if emb_dim > 0 else None
        cell = TGCNSkip if skip else TGCN
        self.cell = cell(in_channels=n_features + emb_dim, out_channels=hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + emb_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_horizons))
        self._batch_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _batched_graph(self, B: int):
        """edge_index/edge_weight pre B nesúvislých kópií grafu (uzly b·6 … b·6+5)."""
        if B not in self._batch_cache:
            E = self.edge_index.shape[1]
            off = (torch.arange(B, device=self.edge_index.device) * self.n_nodes).repeat_interleave(E)
            ei = self.edge_index.repeat(1, B) + off
            ew = self.edge_weight.repeat(B)
            self._batch_cache[B] = (ei, ew)
        return self._batch_cache[B]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, L, N, F] -> ŷ [B, H, N]"""
        B, L, N, F = x.shape
        ei, ew = self._batched_graph(B)
        if self.emb is not None:
            e = self.emb.weight[None, None].expand(B, L, N, -1)
            x = torch.cat([x, e], dim=-1)
        h = None
        for t in range(L):
            h = self.cell(x[:, t].reshape(B * N, -1), ei, ew, h)
        h = h.view(B, N, -1)
        if self.emb is not None:
            h = torch.cat([h, self.emb.weight[None].expand(B, N, -1)], dim=-1)
        return self.head(h).transpose(1, 2)            # [B, H, N]

    def _apply(self, fn, *args, **kwargs):              # to()/cuda()/cpu()/half() idú všetky cez _apply;
        self._batch_cache.clear()                        # cache grafu závisí od zariadenia
        return super()._apply(fn, *args, **kwargs)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ========== tréning (train)
# Tréning TGCN a uloženie predikcií na teste.
#
#     python -m src.models.tgcn train --adj flights --split main --seeds 42
#     python -m src.models.tgcn train --adj all --split all --seeds 42 43 44     # celý experiment
#     python -m src.models.tgcn train --adj flights --skip                       # variant TGCNSkip
#
# --adj   chain | dist | flights | identity (ablácia A = I) | all
# --split main | Q1 | Q2 | Q3 | Q4 | all
#
# Výstupy:
#   results/preds/preds_tgcn_<adj>_<split>_s<seed>.npz   formát dátového kontraktu (save_predictions)
#                                                   (--skip: model „tgcnskip“ namiesto „tgcn“)
#   results/tables/modely/tgcn_runs.csv             hyperparametre, najlepšia epocha, čas, počet parametrov, MAE
#
# Postup (rovnaký pre všetky varianty, aby boli porovnateľné):
#   * vstup: WindowDataset(mode="graph"), príznaky normalizované μ, σ z tréningu daného rozdelenia,
#   * cieľ normalizovaný (normalize_y=True), strata = maskovaná L1 (MAE) iba na platných hodinách,
#   * Adam + weight decay, orezanie gradientu, skoré zastavenie podľa MAE (min) na validácii,
#   * na teste model s najlepšou validačnou MAE, predikcie späť v minútach.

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
    """save_test=False (ladenie): test sa nepredikuje ani neukladá; riadok zapíše ladenie do tgcn_tuning.csv."""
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
    if save_test:
        te = WindowDataset(part="test", **kw)
        E = _tensors(te)
        pt = te.inverse_y(predict(model, E["x"]))
        yt = te.inverse_y(E["y"].numpy())
        mt = E["m"].numpy()
        save_predictions(path("preds") / f"preds_{tag}.npz", yt, pt, mt, E["c"], E["t0"], H)
        test_mae = [float(np.abs(pt - yt)[:, k][mt[:, k] > 0].mean()) for k in range(len(H))]
        log["test_mae_by_h"] = dict(zip(map(int, H), test_mae))
        msg = f"test MAE h={H.tolist()}: {[round(v, 3) for v in test_mae]}"
        log_run(tag, log)
    else:
        msg = "test sa nečíta (ladenie)"
    print(f"{tag}: val {best:.3f} (ep {best_ep}), {msg}, {n_params(model)} param., {train_time:.0f}s", flush=True)
    return log


def log_run(tag: str, log: dict, file: str = "tgcn_runs.csv") -> None:
    """Jeden finálny beh -> riadok v results/tables/modely/tgcn_runs.csv (rovnako ako convlstm_runs.csv)."""
    row = dict(run=tag, model=log["model"], adj=log["adj"], split=log["split"], seed=log["seed"],
               **{("max_epochs" if k == "epochs" else k): v for k, v in log["hp"].items()},
               params=log["n_params"], epochs=log["epochs_run"], best_epoch=log["best_epoch"] + 1,
               train_s=log["train_time_s"], train_mae_min=log["train_mae_min"], val_mae_min=log["best_val_mae"],
               **{f"test_mae_h{h}": v for h, v in log["test_mae_by_h"].items()})
    out = path("model_tables") / file
    df = pd.DataFrame([row])
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("run", keep="last")
    df.to_csv(out, index=False)


def main_train() -> None:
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


# ========== ladenie hyperparametrov (tune)
# Ladenie TGCNSkip s rovnakým rozpočtom ako CNN-LSTM (D): 12 konfigurácií, 1 seed, hlavné rozdelenie.
#
# Mriežka hidden {16, 32, 64} × dropout {0,1; 0,3} × lr {1e-3, 3e-4} = presne 12 konfigurácií
# (predvolená hidden = 32, dropout = 0,1, lr = 1e-3 je jedna z nich). Ladí sa TGCNSkip s maticou
# `flights` (hlavný model C), seed 42, výber podľa validačnej MAE. Test sa nečíta (save_test=False).
# Ostatné hyperparametre (emb_dim, weight decay, batch, patience, L = 24) ostávajú predvolené.
# Hotové konfigurácie sa pri opätovnom spustení preskočia; --workers N spustí N procesov naraz.
# Konfigurácia, ktorá diverguje (NaN), sa zapíše s val_mae_min = NaN a ladenie pokračuje ďalšou.
#
#     python -m src.models.tgcn tune               # výsledok: results/tables/modely/tgcn_tuning.csv
#     python -m src.models.tgcn tune --workers 3

SPACE = dict(hidden=[16, 32, 64], dropout=[0.1, 0.3], lr=[1e-3, 3e-4])
ADJ, SPLIT, SEED, SKIP = "flights", "main", 42, True
TUNING_FILE = path("model_tables") / "tgcn_tuning.csv"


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


def main_tune() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(TUNING_FILE)["run"]) if TUNING_FILE.exists() else set()
    todo = [hp for hp in configs() if run_name(hp) not in done]
    print(f"{len(todo)} z 12 konfigurácií na spustenie ({a.workers} procesy)", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.workers,)) as ex:
        for row in ex.map(_one, todo):
            pd.DataFrame([row]).to_csv(TUNING_FILE, mode="a", header=not TUNING_FILE.exists(), index=False)
            print(f"hotové: {row['run']}  val MAE {row['val_mae_min']:.3f}", flush=True)
    df = pd.read_csv(TUNING_FILE).sort_values("val_mae_min")
    print(df.round(4).to_string(index=False))
    best = df.iloc[0]
    print("\nNajlepšia:", best["run"], "| predvolená vyhrala" if best["run"] == run_name(DEFAULTS)
          else "| treba pretrénovať flights + identity × main, Q1–Q4 × 3 seedy")


def main() -> None:
    cmds = {"train": main_train, "tune": main_tune}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(f"použitie: python -m src.models.tgcn {{{'|'.join(cmds)}}} [voľby]")
    cmds[sys.argv.pop(1)]()


if __name__ == "__main__":
    main()
