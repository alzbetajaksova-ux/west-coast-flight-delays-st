"""Obrázky kapitoly 4: porovnanie troch modelov s VARX z tabuliek src.models.cnn_lstm.compare.

    py -3.11 -m src.models.cnn_lstm.figures      # po compare -> results/figures/D/D1_*.png, D2_*.png

D1 – MAE podľa horizontu (hlavný test | foldy Q1–Q4), 95 % CI.
D2 – MAE podľa počasia v cieľovej hodine, foldy, h = 1 a h = 6, 95 % CI.
Farby modelov sú rovnaké ako na obrázkoch kapitoly 3 (src/eval/figures_c.py).
"""
from __future__ import annotations

import pandas as pd

from src.analysis.temporal.common import plt  # rovnaké rcParams ako ostatné obrázky
from src.data.config import path

T = path("results") / "tables" / "D"
FIG = path("results") / "figures" / "D"

# (popis, farba, značka) – farby ako v src/eval/figures_c.py
MODELS = {
    "linear_varx": ("lineárny VARX", "#1f5fa8", "s"),
    "tgcnskip_flights": ("TGCNSkip flights", "#c0392b", "o"),
    "convlstm_E1": ("ConvLSTM E1", "#e69f00", "D"),
    "cnnlstm_E1": ("CNN-LSTM E1", "#009e73", "^"),
}
CATS = ["Jasno", "Dážď slabý", "Hmla", "Dážď stredný/silný", "Sneh"]
INK = "#333333"


def _errbar(ax, x, d, col, mk, lab):
    ax.errorbar(x, d["MAE"], yerr=[d["MAE"] - d["MAE_lo"], d["MAE_hi"] - d["MAE"]], color=col, marker=mk,
                ms=6, lw=2, capsize=3, elinewidth=1.2, label=lab, zorder=3)


def fig_horizon(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ev, title in zip(axes, ["main", "folds"], ["Hlavný test (nov–dec 2018)", "Foldy Q1–Q4 spolu (celý rok)"]):
        ends = []
        for i, (m, (lab, col, mk)) in enumerate(MODELS.items()):
            d = df[(df["eval"] == ev) & (df["model"] == m)].sort_values("horizon")
            _errbar(ax, d["horizon"] + (i - 1.5) * 0.12, d, col, mk, lab)
            ends.append([d["MAE"].iloc[-1], lab])
        # priame popisy iba pri h = 6, vpravo od intervalov; blízke hodnoty sa odsunú, aby sa neprekrývali
        ends.sort()
        ys = [e[0] for e in ends]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + 0.13)
        for (v, lab), y in zip(ends, ys):
            ax.text(6.42, y, f"{v:.2f}".replace(".", ",") + f"  {lab.replace('lineárny ', '').split()[0]}", va="center", fontsize=8,
                    color=INK)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks([1, 3, 6], ["h = 1", "h = 3", "h = 6"])
        ax.set_xlim(0.4, 8.3)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MAE (min), 95 % CI")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.5, -0.02, "priemer predikcií 3 seedov; interval = blokový bootstrap po dňoch", ha="center",
             fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(FIG / "D1_mae_podla_horizontu.png")
    plt.close(fig)


def fig_weather(df: pd.DataFrame) -> None:
    df = df[df["eval"] == "folds"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, h in zip(axes, [1, 6]):
        for i, (m, (lab, col, mk)) in enumerate(MODELS.items()):
            d = df[(df["model"] == m) & (df["horizon"] == h)].set_index("weather_cat").loc[CATS].reset_index()
            y = pd.Series(range(len(CATS))) + (i - 1.5) * 0.17
            ax.errorbar(d["MAE"], y, xerr=[d["MAE"] - d["MAE_lo"], d["MAE_hi"] - d["MAE"]], color=col, marker=mk,
                        ms=6, lw=0, elinewidth=1.4, capsize=2.5, label=lab, zorder=3)
        ax.set_title(f"h = {h}", loc="left", fontweight="bold")
        ax.set_xlabel("MAE (min), 95 % CI")
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    n = df[(df["model"] == "linear_varx") & (df["horizon"] == 1)].set_index("weather_cat")["n"]
    axes[0].set_yticks(range(len(CATS)), [f"{c}\n(n = {n[c]:,})".replace(",", " ") for c in CATS])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("MAE podľa počasia v cieľovej hodine – foldy Q1–Q4 spolu", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "D2_mae_podla_pocasia.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_horizon(pd.read_csv(T / "D_porovnanie.csv"))
    fig_weather(pd.read_csv(T / "D_porovnanie_pocasie.csv"))
    print("obrázky ->", FIG)


if __name__ == "__main__":
    main()
