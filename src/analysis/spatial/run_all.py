"""Všetky tabuľky a obrázky kapitoly 2 (osoba B).

Spustenie (z koreňa repozitára, ~2 min):
    python -m src.graph.adjacency               # matice adj_* (data/processed/)
    python -m src.analysis.spatial.run_all      # B1–B9 -> results/tables/B, results/figures/B
"""
from __future__ import annotations

from src.analysis.spatial import causes, propagation, spatial, spatiotemporal
from src.analysis.spatial.common import dump_keys


def main() -> None:
    spatial.run()          # B1–B4: účinok počasia po letiskách, mapa, korelácie vs. vzdialenosť, Moranovo I
    spatiotemporal.run()   # B5–B7: korelácie s posunom, advekcia, semivariogram
    propagation.run()      # B8: šírenie meškaní po letoch
    causes.run()           # B9: príčiny meškania
    dump_keys()


if __name__ == "__main__":
    main()
