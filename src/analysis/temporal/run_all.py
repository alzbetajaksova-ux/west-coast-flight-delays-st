"""Spustí celú časovú analýzu osoby A.

    py -3.11 -m src.analysis.temporal.run_all

Obrázky: results/figures/A/, tabuľky: results/tables/A/, kľúčové čísla: results/tables/A/key_numbers.json
"""
from __future__ import annotations

import time

from src.analysis.temporal import checks, content, temporal, weather_impact
from src.analysis.temporal.common import dump_keys


def main() -> None:
    for name, mod in [("A1 obsah", content), ("A2 časové vlastnosti", temporal), ("A3 vplyv počasia", weather_impact),
                      ("A4 kontroly", checks)]:
        t = time.time()
        mod.run()
        print(f"{name}: {time.time() - t:.0f}s")
    dump_keys()
    print("hotovo")


if __name__ == "__main__":
    main()
