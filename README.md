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

## Správa a celý pipeline

Správa je v `report/` po kapitolách (`00_uvod.md` … `06_zdroje.md`). Celá v jednom súbore je
`report/sprava.md` a na odovzdanie `report/sprava.docx` (obsah, číslované obrázky a tabuľky, zoznam zdrojov).
**Skrátená verzia na obhajobu** (24 strán, členená podľa bodov zadania: analýza, TGCN, ConvLSTM,
CNN-LSTM, záver s kľúčovými bodmi a otázkami) je v `report/kratka/` (`00_uvod.md` … `07_zdroje.md`),
zostavená do `report/kratka/sprava_kratka.md` a `sprava_kratka.docx`.
Po zmene ktorejkoľvek kapitoly ich treba vytvoriť znova:

```bash
py -3.11 -m src.report.build_report            # report/sprava.md + report/sprava.docx (docx potrebuje pypandoc_binary)
py -3.11 -m src.report.build_report --kratka   # report/kratka/sprava_kratka.md + .docx
```

**Celý pipeline v poradí** (z koreňa repozitára, surové dáta v `data/raw/`):

```bash
# 1. dáta a analýza (A, B) – spolu ~4 min
py -3.11 -m src.data.clean_flights            # data/interim/flights_*
py -3.11 -m src.data.weather_hourly           # data/interim/weather_*
py -3.11 -m src.data.build_processed          # data/processed/* (dátový kontrakt)
py -3.11 -m src.baselines.baselines           # baseline predikcie + metriky
py -3.11 -m src.analysis.temporal.run_all     # kapitola 1: tabuľky a obrázky A
py -3.11 -m src.graph.adjacency               # matice susednosti
py -3.11 -m src.analysis.spatial.run_all      # kapitola 2: tabuľky a obrázky B
py -3.11 -m src.grid.build_grid               # mriežka X_grid*.npy (nie je v gite)
# 2. tréning modelov (C, D) – hodiny; predikcie sú v gite, takže tento krok sa dá preskočiť
#    príkazy sú v častiach C a D nižšie (TGCN na CPU, ConvLSTM a CNN-LSTM na GPU)
# 3. hodnotenie a správa – ~1 min
py -3.11 -m src.eval.run_c                    # tabuľky C (hlavný test)
py -3.11 -m src.eval.run_c --split folds      # tabuľky C (foldy Q1–Q4)
py -3.11 -m src.eval.figures_c                # obrázky C1–C6
py -3.11 -m src.models.cnn_lstm.compare       # tabuľky D (porovnanie troch modelov)
py -3.11 -m src.models.cnn_lstm.figures       # obrázky D1, D2
py -3.11 -m src.report.build_report           # report/sprava.md, sprava.docx
py -3.11 -m src.report.build_report --kratka  # skrátená verzia report/kratka/sprava_kratka.*
```

**Overené z čistého klonu (5. 12. 2026):** kroky 1 a 3 prebehli z nového `git clone` (Windows, Python 3.11,
`requirements.txt`) za ≈ 5 min bez chyby. Všetky tabuľky a predikcie vyšli zhodné s verziou v gite. Líšili sa iba
tri súbory a len technicky: `flights_clean.parquet` (iné bajty, obsah zhodný), `B3_korelacie_vs_vzdialenost.png`
(bajty obrázka) a `results/tables/B/key_numbers.json` (rozdiel na 14. desatinnom mieste).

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

## Modely TGCN a ConvLSTM + hodnotenie (osoba C) – stav: hotové (TGCN, TGCNSkip, ConvLSTM, ladenie, kapitola 3)

Kapitola: `report/03_tgcn_a_convlstm.md` (formulácia problému, hodnotenie, TGCN, ConvLSTM, porovnanie s CNN-LSTM, overenie H1–H8).

```bash
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44          # TGCN (PyG Temporal)
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44 --skip   # TGCNSkip (naša úprava)
python -m src.models.tgcn.tune --workers 4   # ladenie TGCNSkip (12 konfigurácií) -> tables/C/tgcn_tuning.csv
python -m src.models.convlstm.tune           # ladenie ConvLSTM, 12 × E1/E2 (GPU; po src.grid.build_grid)
python -m src.models.convlstm.train --tuned --split main Q1 Q2 Q3 Q4   # 30 behov ConvLSTM (GPU)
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

ConvLSTM je na CPU veľmi pomalý (desiatky sekúnd na dávku); behy išli na GPU v Kaggli cez
`notebooks/03_convlstm_gpu.ipynb`, ktorý robí presne tieto dva príkazy (postup je v prvej bunke).

**Hlavný výsledok (MAE min, h = 1/3/6, priemer predikcií 3 seedov; hlavný test | foldy Q1–Q4):**
TGCNSkip `flights` 5,89 / 6,78 / 7,41 | 5,67 / 6,50 / 6,92; ConvLSTM E1 6,35 / 7,05 / 7,51 | 6,16 / 6,80 / 7,22;
CNN-LSTM E1 (D) 6,43 / 6,86 / 7,39 | 6,30 / 6,68 / 7,10; VARX 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63.
E2 (počasie mimo letísk) nepomôže ani ConvLSTM, ani CNN-LSTM (H5 sa nepotvrdila).

## Mriežka, CNN-LSTM a porovnanie modelov (osoba D) – stav: hotové, kapitola 4 v `report/04_cnn_lstm_a_porovnanie.md`

`X_grid*.npy` nie sú v gite (62 + 86 MB) – po klonovaní repozitára ich treba najskôr postaviť:

```bash
py -3.11 -m src.grid.build_grid               # data/processed/X_grid*.npy, scaler_grid*.json (~5 s)
# CNN-LSTM: navyše keras + torch; results/preds_cnnlstm_<E1|E2>_<split>_s<seed>.npz, results/tables/D/cnnlstm_runs.csv
py -3.11 -m src.models.cnn_lstm.tune          # 12 konfigurácií × E1, E2 podľa validácie -> cnnlstm_tuning.csv
py -3.11 -m src.models.cnn_lstm.train --variant E1 E2 --split main Q1 Q2 Q3 Q4 --seeds 42 43 44
py -3.11 -m src.models.cnn_lstm.bias          # krok 6: Huber vs. strata MAE vs. lr 3e-4 na validácii -> cnnlstm_bias.csv
py -3.11 -m src.models.cnn_lstm.compare       # TGCNSkip, ConvLSTM, CNN-LSTM, baseline cez src/eval -> results/tables/D/D_*.csv
py -3.11 -m src.models.cnn_lstm.figures       # obrázky kapitoly 4 -> results/figures/D/ (D1 po horizontoch, D2 po počasí)
```

Hodnotenie CNN-LSTM ide cez spoločný kód `src/eval/` (ako TGCN): seedy sa priemerujú ako ensemble
predikcií, MAE jednotlivých seedov je iba stabilita. Preto sú čísla nižšie ako pôvodné „priemer chýb seedov“.

Ladenie (1 seed, validačná MAE, test sa nečíta) vybralo pre E1 aj E2 predvolenú konfiguráciu:
depth 2, filters 32, latent = units 64, dropout 0,2, lr 0,001 (validačná MAE 6,14 a 6,31 min). Rozdiely oproti
ďalším konfiguráciám v poradí (0,01–0,02 min) sú menšie než rozdiely medzi seedmi (0,2–0,3 min).

Foldy Q1–Q4 spolu (8 644 okien, ensemble 3 seedov, MAE min, h = 1/3/6): E1 6,30 / 6,68 / 7,10; E2 6,50 / 6,79 / 7,15;
VARX 6,59 / 7,13 / 7,63.

`compare` zapíše do `results/tables/D/`: `D_porovnanie.csv` (MAE/RMSE s 95 % CI po horizontoch), `D_porovnanie_pocasie.csv`,
`D_porovnanie_letiska.csv`, `D_rozdiely.csv` (ΔMAE s bootstrapom a Diebold–Mariano), `D_modely.csv` (parametre, čas),
`D_letisko_pocasie.csv` (H1) a `D_rozdiely_letiska.csv` (E2 − E1 po letiskách, H5).

| Variant | Súbor | Tvar | Obsah |
|---|---|---|---|
| E1 | `X_grid.npy` | [8760, 23, 17, 9] float16 | 22 príznakov z `X_nodes` v bunkách letísk + `is_airport`; čas na celej mape |
| E2 | `X_grid_E2.npy` | [8760, 32, 17, 9] float16 | kanály E1 + 8 kanálov počasia z 227 staníc (86 buniek) + `has_station` |

Súbory sú nenormalizované; škáluje sa bez centrovania (σ = RMS z tréningu), aby prázdne bunky ostali 0.

```python
from src.grid.grid_dataset import GridDataset
ds = GridDataset("E2", split="main", part="train")   # x [24, 32, 17, 9]; y, mask, t0 ako WindowDataset
# Keras (channels_last): np.moveaxis(x, -3, -1)
```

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
src/models/convlstm/  ConvLSTM (Keras, mriežka od D), tréning a ladenie                  (C)
src/grid/, src/models/cnn_lstm/                                            (D)
src/report/        zostavenie celej správy (build_report)                    (A)
notebooks/         01_temporal.ipynb (A), 02_spatial.ipynb (B), 03_convlstm_gpu.ipynb (C, beh ConvLSTM na Kaggli)
results/           preds_*.npz (baseline: preds_<model>_<split>; modely: preds_<model>_<variant>_<split>_s<seed>)
                   tables/A|B|C|D, figures/A|B|C|D, logs/C (priebeh každého tréningu)
report/            00_uvod.md (A), 01_data_a_casova_analyza.md (A), 02_priestorova_analyza_a_zavery.md (B),
                   03_tgcn_a_convlstm.md (C; na začiatku mapa sekcia -> tabuľky/obrázky),
                   04_cnn_lstm_a_porovnanie.md (D), 05_zaver.md (B, D), 06_zdroje.md;
                   sprava.md a sprava.docx = celá správa (src.report.build_report)
report/kratka/     skrátená verzia na obhajobu (00–07, sprava_kratka.md/.docx; build_report --kratka)
docs/              rozdelenie práce a stav projektu (PDF), pokyny pre osobu C
requirements.txt   presné verzie knižníc pre celý projekt (Python 3.11, Windows, CPU)
```
