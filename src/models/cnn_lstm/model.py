"""CNN-LSTM: najskôr priestor (CNN na každej hodinovej mape), potom čas (LSTM).

TimeDistributed(Conv2D -> pooling) × depth -> sploštenie -> Dense (vektor hodiny) -> LSTM -> H × 6.
Výstup má tvar [S, H, 6, 1], aby sa maska platných hodín dala zadať ako sample_weight [S, H, 6].
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
from keras import layers


def build_model(L: int, rows: int, cols: int, channels: int, n_h: int = 3, n_nodes: int = 6,
                depth: int = 2, filters: int = 32, latent: int = 64, units: int = 64,
                dropout: float = 0.2, lr: float = 1e-3) -> keras.Model:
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
        loss=keras.losses.Huber(reduction="mean_with_sample_weight"),
        weighted_metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model
