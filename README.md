# Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM

Predikcia priemerného hodinového meškania odletov na 6 letiskách západného pobrežia USA
(SEA → PDX → SFO → SJC → LAX → SAN) v roku 2018 na **1, 3 a 6 hodín** dopredu z okna posledných 24 h
a porovnanie troch priestorovo-časových modelov podľa počasia.

## Hlavné výsledky

MAE v minútach pri h = 1 / 3 / 6. Ide o priemer predikcií 3 seedov na 4 štvrťročných foldoch Q1–Q4
(hlavný test november–december je v `results/tables/modely/D_porovnanie.csv`).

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

## Prehľad na obhajobu

| Notebook | Obsah |
|---|---|
| [`notebooks/01_analyza.ipynb`](notebooks/01_analyza.ipynb) | dáta, časové a priestorové vlastnosti, šírenie po letoch, hypotézy H1–H8 |
| [`notebooks/02_modely.ipynb`](notebooks/02_modely.ipynb) | úloha a hodnotenie, TGCN, ConvLSTM, CNN-LSTM, porovnanie podľa horizontu a počasia |

Notebooky nič nepočítajú, iba načítajú hotové tabuľky z `results/` a ukážu obrázky. Dajú sa čítať aj priamo
na GitHube.

## Štruktúra

```
config.yaml                 spoločné parametre (uzly, okno L = 24, horizonty, rozdelenia, kategórie počasia, cesty)
requirements.txt            presné verzie knižníc (Python 3.11, Windows)
data/interim/               vyčistené lety a počasie (z data/raw/, ktoré nie je v gite)
data/processed/             dátový kontrakt pre modely: X_nodes, Y, mask, weather_cat, split, adj_* (matice grafu)

src/data/config.py          načítanie config.yaml a ciest
src/data/prepare.py         čistenie letov a počasia, hodinová agregácia, dátový kontrakt      (A)
src/data/graph.py           matice susednosti grafu letísk (chain, dist, flights)              (B)
src/data/grid.py            mriežka 17 × 9 (E1, E2) a GridDataset                               (D)
src/data/dataset.py         WindowDataset: vstupné okná 24 h a ciele h = 1, 3, 6                 (A)
src/analysis/common.py      načítanie panelu, štýl obrázkov, ukladanie tabuliek
src/analysis/temporal.py    časová analýza: obsah dát, profily, ACF, vplyv počasia v čase       (A)
src/analysis/spatial.py     priestorová analýza: Moranovo I, Mantel, advekcia, šírenie po letoch (B)
src/models/baselines.py     persistence, sezónny, sezónny + AR(1), lineárny VARX                (A)
src/models/tgcn.py          TGCN a TGCNSkip (PyTorch Geometric Temporal): model, tréning, ladenie (C)
src/models/convlstm.py      ConvLSTM (Keras): model, tréning, ladenie                          (C)
src/models/cnn_lstm.py      CNN-LSTM (Keras): model, tréning, ladenie, analýza biasu            (D)
src/evaluation/metrics.py   MAE/RMSE s CI, blokový bootstrap, Diebold–Mariano, porovnávacie tabuľky
src/evaluation/run.py       hodnotenie a porovnanie všetkých modelov, obrázky C a D             (C, D)

notebooks/                  01_analyza, 02_modely (prehľad), convlstm_gpu (tréning ConvLSTM na Kaggli)
results/preds/              predikcie všetkých modelov na teste (preds_<model>_<split>[_s<seed>].npz)
results/logs/               logy tréningu TGCN
results/tables/analyza/     tabuľky analýzy (A*, B*, key_numbers_*.json)
results/tables/modely/      tabuľky modelov (C*, D*, baseline_*, ladenie *_tuning.csv, behy *_runs.csv)
results/figures/            obrázky na obhajobu (analyza/, modely/)
```

## Obrázky na obhajobu

| Obrázok | Čo ukazuje |
|---|---|
| `analyza/A2_profily.png` | denný, týždenný a ročný profil meškania a počasia |
| `analyza/A3_event_study.png` | meškanie narastá 2–4 h po začiatku počasia a po jeho konci doznieva |
| `analyza/B2_mapa_letisk.png` | letiská, letová sieť, meteostanice a skladba počasia |
| `analyza/B1_ucinok_pocasia_po_letiskach.png` | účinok počasia je lokálny (dážď v SFO, hmla v SEA) |
| `analyza/B3_korelacie_vs_vzdialenost.png` | počasie súvisí so vzdialenosťou, meškanie skôr s letovou sieťou |
| `analyza/B8c_prenos_pocasia_cez_lietadla.png` | počasie sa prenáša po letoch cez meškajúce lietadlá |
| `modely/C2_oversmoothing.png` | prečo štandardný TGCN zlyhá a ako pomôže skip cesta |
| `modely/C5_priklad_sfo.png` | príklad: dážď v SFO a predikcie všetkých modelov |
| `modely/D1_mae_podla_horizontu.png` | porovnanie troch modelov a VARX podľa horizontu |
| `modely/D2_mae_podla_pocasia.png` | porovnanie modelov podľa počasia |

## Prostredie

```bash
py -3.11 -m venv C:\Users\<meno>\.venvs\apcd
C:\Users\<meno>\.venvs\apcd\Scripts\python -m pip install -r requirements.txt
```

Prostredie dajte mimo OneDrive, lebo pri dlhej ceste inštalácia `torch` na Windows zlyhá. `torch` je zámerne
verzia 2.8.0 (CPU), lebo PyTorch Geometric Temporal potrebuje `torch-sparse` a `torch-scatter`. Príkazy sa
spúšťajú z koreňa repozitára ako moduly (`python -m ...`).

## Spustenie

Spracované dáta aj predikcie sú v gite, takže tréning sa dá preskočiť. Všetky tabuľky a obrázky
z `results/` vytvoria tieto príkazy (spolu približne 3 minúty):

```bash
python -m src.analysis.temporal      # časová analýza       -> results/tables/analyza, results/figures/analyza
python -m src.analysis.spatial       # priestorová analýza  -> results/tables/analyza, results/figures/analyza
python -m src.models.baselines       # baseline modely      -> results/preds, results/tables/modely
python -m src.evaluation.run         # hodnotenie a porovnanie všetkých modelov -> results/tables/modely, results/figures/modely
```

Spracovanie surových dát (súbory z OneDrive do `data/raw/`):

```bash
python -m src.data.prepare           # lety, počasie, dátový kontrakt (kroky: flights weather processed)
python -m src.data.graph             # matice grafu adj_*
python -m src.data.grid              # mriežka X_grid*.npy (nie je v gite, ~5 s)
```

Tréning modelov (ladenie: 12 konfigurácií, 1 seed, výber podľa validácie; potom 3 seedy):

```bash
python -m src.models.tgcn tune --workers 4
python -m src.models.tgcn train --adj all --split main --seeds 42 43 44 --skip      # TGCNSkip; bez --skip TGCN
python -m src.models.tgcn train --adj flights --split all --seeds 42 43 44 --skip   # foldy Q1–Q4 (aj --adj identity)
python -m src.models.convlstm tune                                                    # GPU, cez notebooks/convlstm_gpu.ipynb
python -m src.models.convlstm train --tuned --split main Q1 Q2 Q3 Q4
python -m src.models.cnn_lstm tune
python -m src.models.cnn_lstm train --variant E1 E2 --split main Q1 Q2 Q3 Q4 --seeds 42 43 44
python -m src.models.cnn_lstm bias       # prečo modely podhodnocujú vrcholy (strata, lr)
```
