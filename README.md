# Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM

Predikcia priemerného hodinového meškania odletov na 6 letiskách západného pobrežia USA
(SEA → PDX → SFO → SJC → LAX → SAN) v roku 2018 na **1, 3 a 6 hodín** dopredu z okna posledných 24 h
a porovnanie troch priestorovo-časových modelov podľa počasia.

## Hlavné výsledky

MAE v minútach pri h = 1 / 3 / 6. Ide o priemer predikcií 3 seedov na 4 štvrťročných foldoch Q1–Q4
(hlavný test november–december je v `results/tables/D/D_porovnanie.csv`).

| Model | Priestor | Parametre | MAE h = 1 / 3 / 6 |
|---|---|---|---|
| lineárny VARX (baseline) | – | 57 024 | 6,59 / 7,13 / 7,63 |
| **TGCNSkip, graf letov** | graf 6 letísk | **12 635** | **5,67 / 6,50 / 6,92** |
| ConvLSTM E1 | mriežka 17 × 9 | 381 155 | 6,16 / 6,80 / 7,22 |
| CNN-LSTM E1 | mriežka 17 × 9 | 92 178 | 6,30 / 6,68 / 7,10 |

* Všetky tri modely prekonajú VARX, ale iba o 0,3–0,9 min. Pri silnom daždi a snehu nie je
  preukázateľne lepší ani jeden.
* Štandardný TGCN je s grafom horší ako bez grafu (oversmoothing). Naša skip cesta (TGCNSkip) to opraví
  a je najlepší model.
* ConvLSTM je lepší ako CNN-LSTM pri h = 1, CNN-LSTM pri h = 3–6.
* Počasie z okolitých staníc (mriežka E2) nepomohlo ani jednému mriežkovému modelu.

## Štruktúra

```
config.yaml           spoločné parametre (uzly, okno L = 24, horizonty, rozdelenia, kategórie počasia, mriežka)
requirements.txt      presné verzie knižníc (Python 3.11, Windows)
data/interim/         vyčistené lety a počasie (z data/raw/, ktoré nie je v gite)
data/processed/       dátový kontrakt pre modely: X_nodes, Y, mask, weather_cat, split, adj_* (matice grafu)
src/data/             čistenie dát, hodinová agregácia, WindowDataset                    (osoba A)
src/analysis/temporal/  analýza: obsah dát, časové vlastnosti, vplyv počasia v čase       (A)
src/analysis/spatial/   analýza: priestor, Moranovo I, semivariogram, šírenie po letoch   (B)
src/graph/            matice susednosti grafu letísk (chain, dist, flights)              (B)
src/baselines/        persistence, sezónny, sezónny + AR(1), lineárny VARX               (A)
src/models/tgcn/      TGCN a TGCNSkip (PyTorch Geometric Temporal)                       (C)
src/models/convlstm/  ConvLSTM (Keras)                                                   (C)
src/grid/             mriežka 17 × 9 pre ConvLSTM a CNN-LSTM (E1, E2)                     (D)
src/models/cnn_lstm/  CNN-LSTM (Keras), porovnanie troch modelov                         (D)
src/eval/             spoločné hodnotenie: MAE/RMSE, blokový bootstrap, Diebold–Mariano  (C)
notebooks/convlstm_gpu.ipynb   ladenie a tréning ConvLSTM na GPU (Kaggle)
results/preds_*.npz   predikcie všetkých modelov na teste
results/tables/       tabuľky výsledkov (A, B analýza; C, D modely)
results/figures/      obrázky na obhajobu
```

## Obrázky na obhajobu

| Obrázok | Čo ukazuje |
|---|---|
| `A/A2_profily.png` | denný, týždenný a ročný profil meškania a počasia |
| `A/A3_event_study.png` | meškanie narastá 2–4 h po začiatku počasia a po jeho konci doznieva |
| `B/B2_mapa_letisk.png` | letiská, letová sieť, meteostanice a skladba počasia |
| `B/B1_ucinok_pocasia_po_letiskach.png` | účinok počasia je lokálny (dážď v SFO, hmla v SEA) |
| `B/B3_korelacie_vs_vzdialenost.png` | počasie súvisí so vzdialenosťou, meškanie skôr s letovou sieťou |
| `B/B8c_prenos_pocasia_cez_lietadla.png` | počasie sa prenáša po letoch cez meškajúce lietadlá |
| `C/C2_oversmoothing.png` | prečo štandardný TGCN zlyhá a ako pomôže skip cesta |
| `C/C5_priklad_sfo.png` | príklad: dážď v SFO a predikcie všetkých modelov |
| `D/D1_mae_podla_horizontu.png` | porovnanie troch modelov a VARX podľa horizontu |
| `D/D2_mae_podla_pocasia.png` | porovnanie modelov podľa počasia |

## Prostredie

```bash
py -3.11 -m venv C:\Users\<meno>\.venvs\apcd
C:\Users\<meno>\.venvs\apcd\Scripts\python -m pip install -r requirements.txt
```

Prostredie dajte mimo OneDrive, lebo pri dlhej ceste inštalácia `torch` na Windows zlyhá. `torch` je zámerne
verzia 2.8.0 (CPU), lebo PyTorch Geometric Temporal potrebuje `torch-sparse` a `torch-scatter`. Príkazy sa
spúšťajú z koreňa repozitára ako moduly (`python -m ...`).

## Spustenie

Spracované dáta aj predikcie sú v gite, takže tréning sa dá preskočiť. Analýza a hodnotenie trvajú
spolu približne 5 minút:

```bash
python -m src.analysis.temporal.run_all       # analýza A -> results/tables/A, figures/A
python -m src.analysis.spatial.run_all        # analýza B -> results/tables/B, figures/B
python -m src.baselines.baselines             # baseline modely
python -m src.eval.run_c                      # TGCN: hlavný test -> results/tables/C
python -m src.eval.run_c --split folds        # TGCN: foldy Q1–Q4
python -m src.eval.figures_c                  # obrázky C2, C5
python -m src.models.cnn_lstm.compare         # porovnanie troch modelov -> results/tables/D
python -m src.models.cnn_lstm.figures         # obrázky D1, D2
```

Spracovanie surových dát (súbory z OneDrive do `data/raw/`):

```bash
python -m src.data.clean_flights
python -m src.data.weather_hourly
python -m src.data.build_processed
python -m src.graph.adjacency
python -m src.grid.build_grid                 # X_grid*.npy (nie sú v gite, ~5 s)
```

Tréning modelov (ladenie: 12 konfigurácií, 1 seed, výber podľa validácie; potom 3 seedy):

```bash
python -m src.models.tgcn.tune --workers 4
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44 --skip   # TGCNSkip; bez --skip TGCN
python -m src.models.tgcn.train --adj flights --split all --seeds 42 43 44 --skip   # foldy Q1–Q4 (aj --adj identity)
python -m src.models.convlstm.tune                                                   # GPU, cez notebook
python -m src.models.convlstm.train --tuned --split main Q1 Q2 Q3 Q4
python -m src.models.cnn_lstm.tune
python -m src.models.cnn_lstm.train --variant E1 E2 --split main Q1 Q2 Q3 Q4 --seeds 42 43 44
python -m src.models.cnn_lstm.bias            # prečo modely podhodnocujú vrcholy (strata, lr)
```
