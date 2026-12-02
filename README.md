# Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM

Predikcia hodinového meškania odletov na 6 letiskách západného pobrežia (SEA → PDX → SFO → SJC → LAX → SAN)
v roku 2018, horizonty 1 / 3 / 6 h, porovnanie modelov po typoch počasia.

## Prostredie

Python 3.11 (`py -3.11`). Všetky príkazy sa spúšťajú z koreňa repozitára ako moduly (`-m`).

Presné verzie všetkých knižníc (A, B aj modely C/D) sú v `requirements.txt`:

```bash
py -3.11 -m venv C:\Users\<meno>\.venvs\apcd
C:\Users\<meno>\.venvs\apcd\Scripts\python -m pip install --upgrade pip
C:\Users\<meno>\.venvs\apcd\Scripts\python -m pip install -r requirements.txt
```

Potom sa namiesto `py -3.11` spúšťa `C:\Users\<meno>\.venvs\apcd\Scripts\python -m ...` (z koreňa repozitára).

* **Prostredie mimo priečinka projektu (krátka cesta).** Pri dlhej ceste k repozitáru (napr. OneDrive)
  inštalácia `torch` na Windows zlyhá na limite 260 znakov.
* **`torch` je zámerne 2.8.0 (CPU).** PyTorch Geometric Temporal vyžaduje `torch-sparse` a `torch-scatter`,
  ktoré majú hotové balíky pre Windows iba po torch 2.8 (`requirements.txt` ich berie z data.pyg.org).
  Pri novšom torch import `TGCN` zlyhá. Verzia pre GPU nie je potrebná – dáta sú malé (8 760 h × 6 uzlov).
* Iba pre A/B stačí aj pôvodné:
  `py -3.11 -m pip install pandas numpy pyarrow scipy scikit-learn statsmodels matplotlib seaborn pyyaml`.

## Dáta (osoba A) – stav: hotové na reálnych dátach

Surové súbory patria do `data/raw/` (zdieľané cez OneDrive, nie v Gite):

```
data/raw/WeatherEvents_Jan2016-Dec2022.csv
data/raw/flights/2018_flights_on_time.csv
data/raw/flights/airports_lookup.csv
```

Spracovanie (spolu ~2 min):

```bash
py -3.11 -m src.data.clean_flights          # data/interim/flights_clean.parquet, flights_hourly.csv
py -3.11 -m src.data.weather_hourly         # data/interim/weather_hourly.csv, weather_region_hourly.parquet
py -3.11 -m src.data.build_processed        # data/processed/* (dátový kontrakt)
py -3.11 -m src.baselines.baselines         # results/preds_<baseline>_<split>.npz + metriky
py -3.11 -m src.analysis.temporal.run_all   # tabuľky/obrázky kapitoly A
```

### Čo kto používa

| Kto | Súbory |
|---|---|
| **B** (priestor) | `data/interim/flights_hourly.csv` a `weather_hourly.csv` (8 760 h × 6 letísk, UTC), `flights_clean.parquet` (všetky lety cez 6 letísk vrátane `dep_utc`/`arr_utc`, `Tail_Number`, príčin meškania), `weather_events_6.csv` (2016–2022), `weather_stations_region.csv` |
| **C** (TGCN, ConvLSTM) | `WindowDataset(mode="graph" / "grid", ...)`, `data/processed/*`, formát a metriky v `src/baselines/evaluate.py` (`save_predictions`, `metrics_table`) |
| **D** (mriežka, CNN-LSTM) | `data/interim/weather_region_hourly.parquet` (227 staníc × hodina, riedko), `weather_stations_region.csv` (stanica → `grid_row`, `grid_col`), `data/processed/grid_index.json`; `X_grid.npy` [8760, C, 17, 9] uložiť do `data/processed/` – `WindowDataset(mode="grid")` ho načíta (+ voliteľne `scaler_grid.json`) |

### Dátový kontrakt (`data/processed/`)

| Súbor | Tvar | Poznámka |
|---|---|---|
| `X_nodes.npy` | [8760, 6, 22] float32 | **nenormalizované**; názvy vo `feature_names.json` |
| `Y.npy` | [8760, 6] float32 | priemerný `DepDelay` (min, orezaný na [−60, 360]); 0, kde mask = 0 |
| `mask.npy` | [8760, 6] uint8 | 1 = aspoň 3 uskutočnené odlety |
| `weather_cat.npy` | [8760, 6] int8 | 0 Jasno, 1 Dážď slabý, 2 Dážď stredný/silný, 3 Hmla, 4 Sneh |
| `timestamps.csv` | 8 760 riadkov | `t`, `time_utc`, `time_local`, časť každého rozdelenia |
| `split.json` | – | `main` + foldy `Q1`–`Q4` ako inkluzívne rozsahy indexov, medzera 30 h |
| `scaler.json` | – | μ, σ z tréningu pre každé rozdelenie zvlášť |
| `grid_index.json` | 6 × (riadok, stĺpec) | riadok 0 = 49° N, stĺpec 0 = 125° W |

Poradie uzlov všade: `[SEA, PDX, SFO, SJC, LAX, SAN]`.

### WindowDataset

```python
from src.data.window_dataset import WindowDataset

tr = WindowDataset(mode="graph", L=24, H=(1, 3, 6), split="main", part="train")   # PyTorch Dataset
item = tr[0]   # x [24,6,22], y [3,6], mask [3,6], weather_cat [3,6], t0
arr = WindowDataset(split="Q1", part="test").as_arrays()   # pre Keras: dict s osou S
# normalize_y=True -> cieľ normalizovaný, späť cez ds.inverse_y(...)
# oracle_weather=True -> navyše x_future_weather (počasie v T+h) – iba označený experiment
```

### Predikcie a hodnotenie

Každý model uloží test ako `results/preds_<model>_<variant>.npz`:
`y_true, y_pred, mask, weather_cat` [S, 3, 6], `t0` [S], `horizons` [3].

```python
from src.baselines.evaluate import save_predictions, load_predictions, metrics_table
p = load_predictions([f"results/preds_tgcn_E1_{q}.npz" for q in ["Q1","Q2","Q3","Q4"]])
metrics_table(p, by=("horizon", "weather_cat"))   # MAE/RMSE + n + 95 % blokový bootstrap
```

**Referenčné baseline (hlavný test, MAE min, h = 1/3/6):** lineárny VARX 6,76 / 7,52 / 8,31;
sezónny + AR(1) 7,53 / 7,88 / 8,19; persistence 8,29 / 9,40 / 10,51.

## Priestorová analýza (osoba B) – stav: hotové

```bash
py -3.11 -m src.graph.adjacency               # data/processed/adj_*.npy
py -3.11 -m src.analysis.spatial.run_all      # tabuľky/obrázky kapitoly B (~1 min)
```

**Matice susednosti pre TGCN** (`data/processed/`, [6, 6] float32, poradie uzlov ako vyššie, diagonála 0 –
GCN si A + I a normalizáciu pridá sám):

| Súbor | Obsah |
|---|---|
| `adj_chain.npy` | reťazec SEA–PDX–SFO–SJC–LAX–SAN, váha 1 |
| `adj_dist.npy` | Gaussovo jadro z haversinovej vzdialenosti, σ = 501 km, váhy < 0,1 -> 0 |
| `adj_flights.npy` | počet letov medzi dvojicami 2018 (oba smery) / maximum |
| `adj_flights_directed.npy`, `distance_km.npy`, `adj_meta.json` | smerové počty letov, vzdialenosti, popis |

```python
from src.graph.adjacency import load_adj, to_edge_index
A = load_adj("flights")              # "chain" | "dist" | "flights" | "identity" (ablácia A = I)
edge_index, edge_weight = to_edge_index(A)   # pre PyTorch Geometric Temporal
```

Hypotézy pre modely (H1–H8) sú v `report/02_priestorova_analyza_a_zavery.md`, časť 2.11.

## Modely TGCN a ConvLSTM + hodnotenie (osoba C) – stav: TGCN hotový, ConvLSTM čaká na `X_grid`

Kapitola: `report/03_tgcn_a_convlstm.md` (formulácia problému, hodnotenie, TGCN, overenie H1–H8).

```bash
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44          # TGCN (PyG Temporal)
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44 --skip   # TGCNSkip (naša úprava)
python -m src.eval.run_c                     # tabuľky results/tables/C/ (hlavné rozdelenie)
python -m src.eval.run_c --split folds       # Q1–Q4 spolu
python -m src.eval.figures_c                 # obrázky results/figures/C/ (C1–C6)
```

**Názvy predikcií:** `results/preds_<model>_<variant>_<split>_s<seed>.npz` (napr. `preds_tgcnskip_flights_Q1_s43.npz`).
`run_c` nájde každý model v tomto tvare sám – D stačí ukladať `preds_cnnlstm_<variant>_<split>_s<seed>.npz`.

**Porovnanie dvoch modelov** (`src/eval/compare.py`, pre C aj D):

```python
from src.eval import load, average_seeds, compare_table, pairwise_table
m = {"tgcn": average_seeds([load(f"results/preds_tgcnskip_flights_main_s{s}.npz") for s in (42, 43, 44)]),
     "varx": "results/preds_linear_varx_main.npz"}
compare_table(m, by=("horizon", "weather_cat"))          # MAE/RMSE + n + 95 % CI
pairwise_table(m, by=("horizon",))                       # ΔMAE (A − B) + CI, p_boot, Diebold–Mariano
```

**Hlavný výsledok (hlavný test, MAE min, h = 1/3/6, 3 seedy):** TGCNSkip `flights` 5,92 / 6,82 / 7,47;
štandardný TGCN `flights` 6,65 / 7,14 / 7,62; VARX 6,76 / 7,52 / 8,31.

## Štruktúra

```
config.yaml        spoločné parametre (L, H, uzly, rozdelenia, kategórie, mriežka)
data/              raw / interim (A) / processed (A, B: adj_*, D: X_grid)
src/data/          čistenie, agregácia, kontrakt, WindowDataset              (A)
src/analysis/temporal/  obsah, časové vlastnosti, vplyv počasia, kontroly  (A)
src/baselines/     persistence, sezónny, sezónny+AR(1), VARX, hodnotenie    (A)
src/analysis/spatial/, src/graph/                                          (B)
src/eval/          spoločné hodnotenie modelov (compare), tabuľky (run_c), obrázky (figures_c) (C)
src/models/tgcn/   TGCN + TGCNSkip (PyTorch Geometric Temporal), tréning               (C)
src/models/convlstm/  ConvLSTM (Keras) – zatiaľ prázdne, čaká na X_grid            (C)
src/grid/, src/models/cnn_lstm/                                            (D)
notebooks/         01_temporal.ipynb (A), 02_spatial.ipynb (B)
results/           preds_*.npz (baseline: preds_<model>_<split>; modely: preds_<model>_<variant>_<split>_s<seed>)
                   tables/A|B|C, figures/A|B|C, logs/C (priebeh každého tréningu)
report/            01_data_a_casova_analyza.md (A), 02_priestorova_analyza_a_zavery.md (B),
                   03_tgcn_a_convlstm.md (C; na začiatku mapa sekcia -> tabuľky/obrázky)
requirements.txt   presné verzie knižníc pre celý projekt (Python 3.11, Windows, CPU)
```
