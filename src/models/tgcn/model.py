"""TGCN prediktor: letiská ako uzly grafu, čas cez GRU s grafovou konvolúciou v bránach.

Bunka `TGCN` z PyTorch Geometric Temporal (Zhao et al., 2019) v každom kroku t:
    Z_t = σ(W_z [GCN_z(X_t, A) ‖ H_{t-1}])          aktualizačná brána
    R_t = σ(W_r [GCN_r(X_t, A) ‖ H_{t-1}])          resetovacia brána
    H̃_t = tanh(W_h [GCN_h(X_t, A) ‖ R_t ⊙ H_{t-1}])
    H_t = Z_t ⊙ H_{t-1} + (1 − Z_t) ⊙ H̃_t
GCN(X, A) = D̂^{-1/2}(A + I)D̂^{-1/2} X Θ – každé letisko vidí svoje príznaky a vážené príznaky susedov.
Pozn.: v tejto implementácii sa konvolúcia robí iba na vstupe X_t, skrytý stav H sa medzi uzlami
nemieša; priestor vstupuje do stavu cez príznaky susedov v každom z L krokov.

Ablácia A = I: prázdny graf (load_adj("identity")), GCN pridá iba slučky -> GCN = lineárna vrstva
na uzle, model je 6 nezávislých GRU so zdieľanými váhami (bez priestorovej informácie).

Okolo bunky:
  * vstup: [B, L, 6, F] príznaky uzlov + naučiteľné vnorenie letiska (emb_dim) – zdieľané váhy
    potom môžu mať rôznu citlivosť letísk (B, kap. 2.2),
  * L krokov TGCN, posledný skrytý stav H_L [B, 6, hidden],
  * hlava: MLP na každom uzle -> H horizontov naraz (priama viachorizontová predikcia) -> [B, H, 6].
Dávky: B grafov sa spojí do jedného nesúvislého grafu s B·6 uzlami (štandardný trik v PyG).

Variant skip=True (`TGCNSkip`, naša úprava – v správe označiť ako úpravu, nie štandardný TGCN):
    brány dostanú navyše vlastné príznaky uzla bez konvolúcie, [GCN(X_t, A) ‖ X_t ‖ H_{t-1}].
Dôvod: pri hustom grafe (adj_flights) normalizovaná konvolúcia D̂^{-1/2}(A+I)D̂^{-1/2} dá vlastnému
uzlu iba ≈ 1/5 váhy a jeho signál (posledné meškanie, aktuálne počasie) sa rozriedi susedmi
(oversmoothing). Skip cesta oddelí „čo sa deje u mňa“ od „čo sa deje u susedov“. Pri A = I je
skip variant ekvivalentný štandardnému (len redundantný vstup).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric_temporal.nn.recurrent import TGCN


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
