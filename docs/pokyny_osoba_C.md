# Pokyny pre osobu C – fáza 2 (TGCN ladenie, ConvLSTM)

*Stav k 3. 12. 2026. Nadväzuje na dokument „Stav projektu a ďalšie kroky – počasie vs. meškanie letov“ (PDF v koreňovom priečinku repozitára), kroky 4–9.*

## Čo sa zmenilo v `main` (PR #3)

- Tvoja vetva `osoba-c` aj vetva `osoba-d` sú zlúčené v `main`.
- **Predikcie majú jednu schému:** `results/preds_<model>_<variant>_<split>_s<seed>.npz`. D premenoval CNN-LSTM na `preds_cnnlstm_<E1|E2>_<split>_s<seed>.npz`, takže `py -3.11 -m src.eval.run_c` teraz hodnotí TGCN, CNN-LSTM aj baseline modely naraz.
- **Seedy sa priemerujú všade rovnako ako u teba:** ensemble predikcií ide do MAE/RMSE, intervalov a testov, MAE jednotlivých seedov je iba stabilita. `src/models/cnn_lstm/compare.py` je teraz len tenký obal nad `src/eval/`.
- **`run_c.discover` berie iba finálne modely:** `tgcn|tgcnskip_<chain|dist|flights|identity>` a `cnnlstm|convlstm_<E1|E2>`. Behy s inými hyperparametrami (napr. `cnnlstm_E1_L48`) vynechá a vypíše. Ak má niektorý model iné testovacie okná (`t0`), `run_c` skončí chybou namiesto tichého orezania testu všetkých modelov.
- **`X_grid*.npy` nie sú v gite** (62 + 86 MB). Postav ich lokálne (~5 s): `py -3.11 -m src.grid.build_grid`.
- `clean_flights.py` číta lety po blokoch, celý pipeline teda prebehne aj s 8 GB RAM. Výstupy sú zhodné s predchádzajúcou verziou.

## Ako začať

```bash
git checkout osoba-c
git pull
git merge origin/main               # osoba-c je už v main, ide o fast-forward bez konfliktov
py -3.11 -m src.grid.build_grid     # data/processed/X_grid.npy, X_grid_E2.npy
py -3.11 -m src.eval.run_c          # kontrola: medzi modelmi musia byť aj cnnlstm_E1, cnnlstm_E2
```

Prostredie: `requirements.txt` (Windows, Python 3.11, torch 2.8 CPU kvôli `torch-sparse`).

## Krok 4 – ladenie TGCNSkip s rovnakým rozpočtom ako D

Cieľ: férové porovnanie modelov, keďže D ladil 12 konfigurácií a TGCN zatiaľ 0.

1. **Test sa pri ladení nesmie čítať.** `src/models/tgcn/train.py` dnes vždy ukladá testové predikcie a vypisuje test MAE. Pridaj do `train_one` parameter `save_test: bool = True` a pri ladení ho nastav na `False`, rovnako ako `train_one(..., save_test=False)` u D.
2. **Nový `src/models/tgcn/tune.py`:** 12 konfigurácií, napr. `hidden` {16, 32, 64} × `dropout` {0,1; 0,3} × `lr` {1e-3; 3e-4}. Predvolená konfigurácia (32 / 0,1 / 1e-3) je medzi nimi. Ladí sa TGCNSkip s `adj_flights`, seed 42, iba hlavné rozdelenie a vyberá sa podľa validačnej MAE.
3. **Tabuľka ladenia:** `results/tables/C/tgcn_tuning.csv` v rovnakom tvare ako `results/tables/D/cnnlstm_tuning.csv`: `run, variant, split, seed, <hyperparametre>, params, epochs, best_epoch, train_s, train_mae_min, val_mae_min`.
4. **Pretrénovanie:** ak vyhrá predvolená konfigurácia, existujúce predikcie už sú s ňou a pretrénovanie odpadá. Inak pretrénuj `flights` a `identity` × `main`, `Q1`–`Q4` × seedy 42, 43, 44 (30 behov) a v kapitole uveď, že `chain` a `dist` ostali na predvolených hodnotách.
5. **Pred ladením oprav review nález č. 4:** ak validačná MAE nikdy neklesne (napr. NaN pri vysokom `lr`), `best_state` ostane `None` a `load_state_dict(None)` spadne, takže sa stratí aj log. Ulož stav po prvej epoche alebo pri NaN skonči jasnou chybou.

Čas: jeden beh TGCNSkip trvá 7–15 min na CPU. Ladenie zaberie ~2 h, pretrénovanie ~5 h. Behy sa dajú púšťať paralelne v niekoľkých procesoch.

## Krok 5 – ConvLSTM (`src/models/convlstm/`, Keras)

- **Vstup:** `GridDataset("E1" | "E2", split=..., part=...)` z `src/grid/grid_dataset.py`. Os kanálov daj na koniec: `np.moveaxis(x, -3, -1)`. Pozri `Batches` v `src/models/cnn_lstm/train.py`, ktorý sa dá použiť takmer bez zmeny.
- **Architektúra:** `ConvLSTM2D(32, 5×5, return_sequences=True)` → `ConvLSTM2D(32, 5×5)` → `Conv2D(3, 1×1)`. Z výstupnej mapy vyber 6 buniek letísk podľa `data/processed/grid_index.json` → `[H, 6]`. Jadro 5 × 5, lebo SFO a LAX sú ~4 bunky od seba.
- **Tréning ako D:** strata Huber s maskou, early stopping na validačnej MAE a 12 konfigurácií ladenia (1 seed, `main`, `save_test=False`). Potom E1, E2 × `main`, `Q1`–`Q4` × 3 seedy = 30 behov.
- **Uloženie:** `preds_convlstm_<E1|E2>_<split>_s<seed>.npz` cez `save_predictions`. Iba s týmto názvom ho `run_c` nájde. Do názvu nedávaj zmenené hyperparametre, tie patria iba do tabuľky ladenia.
- **Interpretácia:** E1 vs. E2 ako prínos priestorovej informácie (obdoba ablácie A = I pri TGCN), overenie H5.

ConvLSTM je výpočtovo najťažší model, preto ho púšťaj cez noc.

## Krok 6 – podhodnocovanie (spolu s D)

Všetky neurónové modely na hlavnom teste podhodnocujú meškanie o 3–4 min (bias pri h = 3: TGCNSkip −3,61, CNN-LSTM E1 −3,52, VARX −1,06). D skúša stratu MAE namiesto Huber a `lr` 3·10⁻⁴. Výsledok si vymeňte, lebo vysvetlenie (šikmé rozdelenie cieľa, L1/Huber ťahá k mediánu) patrí aj do tvojej kapitoly.

## Ďalšie nálezy z review PR #3 v tvojom kóde

| # | Súbor | Problém | Priorita |
|---|---|---|---|
| 3 | `src/eval/run_c.py`, `hypotheses` (H4) | `paired_bootstrap` dostáva nezarovnané predikcie. Dnes to funguje, lebo všetky modely majú rovnaké `t0`; pred volaním použi `align(...)`. | stredná |
| 4 | `src/models/tgcn/train.py` | `best_state = None` pri NaN (pozri krok 4) | **pred ladením** |
| 5 | `src/eval/compare.py`, `diebold_mariano` | na foldoch Newey–West spája hranice Q1–Q4 ako susedné hodiny, `p_dm` je mierne nepresné. Stačí to spomenúť v kapitole. | nízka |
| 6 | `src/models/tgcn/model.py` | cache grafu sa nemaže pri `model.cuda()` / `model.cpu()` (na CPU sa neprejaví) | nízka |
| 7 | `src/eval/figures_c.py`, C6 | legenda vynechá model, ak chýba log pre seed 42 | nízka |

## Potom (fáza 3)

- **Krok 8:** rozšír `C5_priklad_sfo.png` o ConvLSTM a CNN-LSTM (skutočné meškanie a predikcie h = 3 počas jednej daždivej udalosti v novembri 2018).
- **Krok 9:** kapitola 3.10–3.12 v `report/03_tgcn_a_convlstm.md`: ako ConvLSTM pracuje s priestorom (konvolúcia v bránach, stav ako mapa) a časom, výsledky, rozdiely graf vs. mriežka, počet parametrov, výhody a obmedzenia. V odseku 3.1 aktualizuj, že ConvLSTM už „nečaká na `X_grid`“.
- **Odovzdanie:** PR `osoba-c` → `main`, ktorý skontroluje ďalší člen tímu. Hotové, keď `py -3.11 -m src.eval.run_c` aj `--split folds` vypíšu `convlstm_E1` a `convlstm_E2`.

Na kroky 4 a 5 nadväzuje porovnanie troch modelov (krok 7, D) a záver (krok 11, B a D).
