"""ConvLSTM: priestor a čas naraz – konvolúcia je priamo v bránach LSTM, stav je mapa [17, 9, filters].

ConvLSTM2D(return_sequences=True) × (depth − 1) -> ConvLSTM2D (posledný krok) -> Dropout
-> Conv2D(H, 1×1) = mapa predikcií [17, 9, H] -> výber 6 buniek letísk (grid_index.json) -> [H, 6].

Jadro 5 × 5 má dosah 2 bunky na vrstvu, dve vrstvy teda 4 bunky v jednom časovom kroku. SFO (11, 2)
a LAX (15, 6) sú práve 4 bunky od seba, takže sa „vidia“ už v rámci jednej hodiny; ďalej sa informácia
šíri cez skrytý stav (konvolúcia aj na H).
Výstup má tvar [S, H, 6, 1] ako CNN-LSTM, aby sa maska platných hodín dala zadať ako sample_weight.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
from keras import layers, ops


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
