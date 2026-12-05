# 3 Formulácia problému, TGCN a ConvLSTM

*Autor kapitoly: osoba C. Kód: `src/eval/`, `src/models/tgcn/`, `src/models/convlstm/`. Všetky čísla sú
reprodukovateľné príkazmi na konci kapitoly; tabuľky sú v `results/tables/C/`, obrázky
v `results/figures/C/`, predikcie v `results/preds_<model>_<matica>_<split>_s<seed>.npz`, priebeh tréningu
v `results/logs/C/`.*

Kapitoly 1 a 2 opísali dáta, ich časovú a priestorovú štruktúru a sformulovali hypotézy H1–H8.
Táto kapitola **definuje predikčnú úlohu, spoločný spôsob hodnotenia všetkých modelov a prvé dva
modely – TGCN (graf letísk) a ConvLSTM (mriežka)** – a overuje, ktoré hypotézy z analýzy platia.
Každé zistenie má číslo, 95 % interval a odkaz na tabuľku.

### Mapa kapitoly: sekcia → tabuľky, obrázky, kód

Tabuľky sú v `results/tables/C/`, obrázky v `results/figures/C/`. Prefix tabuľky `C_main_` = hlavný test
(nov–dec), `C_folds_` = 4 štvrťročné foldy spolu; `tgcn` = štandardný TGCN, `tgcnskip` = variant 3.5.

*Tabuľka 3.1: Mapa kapitoly: sekcie, tabuľky, obrázky a kód.*

| Sekcia | Obsah | Tabuľky | Obrázky | Kód |
|---|---|---|---|---|
| 3.1 | formulácia problému | – (čísla z kap. 1 a 2) | – | – |
| 3.2 | spoločné hodnotenie | – | – | `src/eval/compare.py` |
| 3.3 | TGCN: architektúra, tréning, ladenie | `tgcn_tuning` | – | `src/models/tgcn/model.py`, `train.py`, `tune.py` |
| 3.4 | TGCN vs. baseline, stabilita seedov | `C_main_by_horizon`, `C_main_seeds`, `C_main_vs_baseline` | obr. 3.1, 3.2 | `src/eval/run_c.py` |
| 3.5 | oversmoothing, TGCNSkip | `C_main_skip_vs_tgcn`, `C_main_graf_vs_identity` | obr. 3.3 | `TGCNSkip` v `model.py` |
| 3.6 | hypotézy H2–H4, H7, H8 | `C_main_<tgcn\|tgcnskip>_H2_matice`, `…_H3_ablacia`, `…_H4_SFO_dazd` | obr. 3.3b | `run_c.py` |
| 3.7 | po počasí a letiskách, príklad SFO, podhodnocovanie | `C_main_by_weather`, `C_main_by_airport`, `C_main_by_horizon` (stĺpec `bias`) | obr. 3.4, 3.5 | – |
| 3.8 | foldy, sneh | `C_folds_by_horizon`, `C_folds_by_weather`, `C_folds_by_airport`, `C_folds_seeds`, `C_folds_vs_baseline`, `C_folds_tgcnskip_H3_ablacia`, `C_folds_tgcnskip_H4_SFO_dazd` | obr. 3.1 vpravo, 3.6 | – |
| 3.9 | výhody a obmedzenia TGCN | – | – | – |
| 3.10 | ConvLSTM: architektúra, ladenie | `convlstm_tuning`, `convlstm_runs` | – | `src/models/convlstm/model.py`, `train.py`, `tune.py` |
| 3.11 | ConvLSTM vs. TGCN vs. CNN-LSTM, E1 vs. E2 (H5) | `C_main_by_horizon`, `C_folds_by_horizon`, `C_folds_by_weather`, `C_folds_by_airport`, `C_*_seeds` | obr. 3.5 | `run_c.py`, `figures_c.py` |
| 3.12 | graf vs. mriežka, otvorené body | – | – | – |

Stĺpce tabuliek: `n` = počet platných letisko-hodín, `MAE_lo/hi` = 95 % CI; v párových tabuľkách
`dMAE` = MAE(A) − MAE(B) (záporné = A lepší), `p_boot` = párový bootstrap, `DM`/`p_dm` = Diebold–Mariano.
Priebeh každého tréningového behu je v `results/logs/C/<model>_<matica>_<split>_s<seed>.json`.

---

## 3.1 Formulácia problému

**Čo predikujeme.** Priemerné meškanie odletov *y*<sub>i,t</sub> (min) z letiska *i* ∈ {SEA, PDX,
SFO, SJC, LAX, SAN} v hodine *t* (plánovaný odlet v UTC, 1.2) na **h = 1, 3 a 6 hodín dopredu**,
naraz pre všetkých 6 letísk:

  ŷ<sub>t+h</sub> = f( X<sub>t−23</sub>, …, X<sub>t</sub> ),  X<sub>t</sub> ∈ ℝ<sup>6 × 22</sup>,  h ∈ {1, 3, 6}

Vstupom je okno **L = 24 h** príznakov všetkých letísk (počasie, závažnosť, zrážky, počet letov,
minulé meškanie, meškanie príletov, kalendár; `feature_names.json`). Predikcia je **priama
viachorizontová** – jeden model dá všetky tri horizonty naraz, chyby sa neprenášajú z kroku na krok.

**Prečo práve takto.**

* *Hodina* je najkratší krok, pri ktorom má cieľ zmysel: medián 15 odletov na platnú hodinu, udalosti
  počasia trvajú medián 1 h (1.3). Pri dennom priemere by sa účinok počasia stratil.
* *Horizonty 1–6 h* pokrývajú pásmo, kde meškanie ešte „pamätá“ minulosť: ACF anomálie klesá
  z 0,42 (1 h) na 0,23 (6 h), PACF je významná iba pri posunoch 1 a 2 (1.4). Nad 6 h by model
  predpovedal prakticky už len sezónny profil.
* *Odlety, nie prílety* – odlet je viazaný na počasie na letisku, kde nastáva (predikujeme z
  pozorovaného počasia na tom istom uzle); meškanie príletu je ako príznak na vstupe.
* *Iba pozorované počasie do času t.* Budúce namerané počasie v čase predikcie nepoznáme;
  variant s počasím v t + h („oracle“) by bol iba označený experiment.

**Prečo je to priestorovo-časová úloha.** Účinok počasia je vlastnosťou konkrétneho letiska
(interakcia letisko × počasie, F = 5,5, p ≈ 4·10⁻¹⁰, 2.2), počasie je priestorový proces s dosahom
≈ 500 km, ktorý sa presúva zo severu na juh (2.3, 2.6), a meškanie sa medzi letiskami šíri po letovej
sieti (Mantel s `adj_flights` r = 0,61, 2.8) a je priestorovo-časovo neseparabilné (2.7). Úloha teda
potrebuje model, ktorý vie spojiť históriu letiska s informáciou od ostatných letísk.

**Hodnotenie.** Maska vylučuje hodiny s menej ako 3 odletmi (22 % letisko-hodín, hlavne noc) zo
straty aj z metrík. Hlavné rozdelenie (1.7): tréning 1. 1.–31. 8., validácia 9.–10., test 11.–12.
2018 (1 435 testovacích okien, 6 595 platných letisko-hodín na horizont), medzery 30 h. Keďže hlavný
test neobsahuje sneh, hodnotenie po počasí robíme aj na **4 štvrťročných foldoch** (Q1 má 61 h snehu).
Metriky: MAE a RMSE v minútach po horizontoch, kategóriách počasia a letiskách, vždy s počtom hodín
a 95 % blokovým bootstrapom po dňoch.

**Referencia.** Neurónové modely musia prekonať baseline od A (1.8), hlavne **lineárny VARX**
(MAE 6,76 / 7,52 / 8,31 min) a pri h = 6 **sezónny + AR(1)** (8,19 min).

**Dve reprezentácie toho istého vstupu.** TGCN dostane X<sub>t</sub> ako graf 6 uzlov × 22 príznakov.
ConvLSTM a CNN-LSTM (D) dostanú mriežku 17 × 9 buniek po 1° (`GridDataset`, `src/grid/`):

* **E1** (23 kanálov) – tých istých 22 príznakov v bunkách 6 letísk + maska letísk, kalendár na celej
  mape. Nesie presne tú istú informáciu ako vstup TGCN, rozdiel je iba v tom, ako model priestor spracuje.
* **E2** (32 kanálov) – E1 + počasie zo všetkých 227 staníc regiónu agregované po bunkách (podiely
  kategórií, závažnosť, zrážky, čas od udalosti) + maska buniek so stanicou. Rozdiel E2 − E1 je prínos
  počasia **mimo letísk** (H5).

Cieľ a maska sú v oboch prípadoch tie isté [6 letísk × 3 horizonty]; mriežkové modely predikujú iba
v bunkách letísk.

*Pre modely:* všetky modely dostanú rovnaké okná (`WindowDataset` / `GridDataset`), rovnaké rozdelenia,
rovnakú normalizáciu (parametre iba z tréningu) a ukladajú predikcie v rovnakom formáte. Porovnávajú sa
výhradne zo súborov `preds_*.npz`, nie z kódu modelov. Hyperparametre každého modelu sa ladia s rovnakým
rozpočtom: **12 konfigurácií, 1 seed, hlavné rozdelenie, výber podľa validačnej MAE**, test sa pri ladení
nečíta.

## 3.2 Spoločné hodnotenie modelov

(`src/eval/compare.py`, `src/eval/run_c.py`; nadväzuje na `src/baselines/evaluate.py` od A)

Hodnotiaci modul je spoločný pre C aj D. Okrem metrík od A (MAE, RMSE, n, bootstrap CI) pridáva to,
čo treba na **porovnanie dvoch modelov**:

*Tabuľka 3.2: Funkcie spoločného hodnotiaceho modulu `src/eval/compare.py`.*

| Funkcia | Čo robí |
|---|---|
| `align(...)` | zarovná predikcie na spoločné t0 a overí, že y_true a maska sú rovnaké |
| `average_seeds(...)` | priemer predikcií z 3 behov (seedov) toho istého modelu |
| `paired_bootstrap(...)` | ΔMAE = A − B s 95 % CI; párový blokový bootstrap po dňoch [14] (oba modely na rovnakých dňoch); funguje aj na nesúvislých podmnožinách (kategória, letisko) |
| `diebold_mariano(...)` | DM test rovnakej presnosti [7] na rade d<sub>t</sub> = priemer cez platné letiská \|e<sub>A</sub>\| − \|e<sub>B</sub>\|; Newey–West [19] rozptyl s oneskorením max(h − 1, ⌊T<sup>1/3</sup>⌋), korekcia Harvey–Leybourne–Newbold [9], t-rozdelenie |
| `cell_mask`, `weather_at` | výber buniek podľa horizontu, kategórie, letiska alebo počasia na *inom* letisku (H4) |
| `pairwise_table` | tabuľka dvojíc: ΔMAE, CI, p<sub>boot</sub>, DM, p<sub>DM</sub> |

**Konvencia:** záporné ΔMAE znamená, že model A je lepší. Párový test je silnejší ako porovnanie
dvoch samostatných intervalov: CI jednotlivých modelov sa prekrývajú (chyba silno závisí od dňa),
ale rozdiel na tých istých hodinách môže byť jednoznačný.

**Kontrola správnosti:** model porovnaný sám so sebou dá ΔMAE = 0; metriky baseline sa zhodujú
s tabuľkami A (VARX 6,76 / 7,52 / 8,31). Bootstrap a DM dávajú rovnaké závery – napr. VARX vs.
sezónny + AR(1) pri h = 6: ΔMAE = +0,12 (−0,12; 0,36), p<sub>DM</sub> = 0,30, teda nerozlíšiteľné.

Pri modeloch s 3 seedmi uvádzame (a) **priemer ± sm. odchýlku MAE cez seedy** (stabilita tréningu,
`C_<split>_seeds.csv`) a (b) metriky a párové testy pre **priemer predikcií cez seedy** (ensemble).

## 3.3 TGCN: ako pracuje s priestorom a časom

(`src/models/tgcn/model.py`, PyTorch Geometric Temporal 0.56 [21] nad PyTorch [20], trieda `TGCN`; Zhao a kol. [23])

TGCN spája **grafovú konvolúciu** [13] (priestor, prednáška 04 [24] – matica váh W) s **GRU** [3] (čas, prednáška 07).
Letiská sú uzly grafu, hrany určuje matica susednosti A od B (2.1). V každom z L = 24 krokov:

  GCN(X, A) = D̂<sup>−1/2</sup>(A + I)D̂<sup>−1/2</sup> X Θ  
  Z<sub>t</sub> = σ( W<sub>z</sub> [ GCN<sub>z</sub>(X<sub>t</sub>, A) ‖ H<sub>t−1</sub> ] )  aktualizačná brána  
  R<sub>t</sub> = σ( W<sub>r</sub> [ GCN<sub>r</sub>(X<sub>t</sub>, A) ‖ H<sub>t−1</sub> ] )  resetovacia brána  
  H̃<sub>t</sub> = tanh( W<sub>h</sub> [ GCN<sub>h</sub>(X<sub>t</sub>, A) ‖ R<sub>t</sub> ⊙ H<sub>t−1</sub> ] )  
  H<sub>t</sub> = Z<sub>t</sub> ⊙ H<sub>t−1</sub> + (1 − Z<sub>t</sub>) ⊙ H̃<sub>t</sub>

* **Priestor:** GCN nahradí príznaky letiska váženým priemerom príznakov jeho a susedov (normalizácia
  stupňom). Váhy Θ, W sú **zdieľané** všetkými letiskami.
* **Čas:** GRU drží pre každé letisko skrytý stav H (32 čísel), brány rozhodujú, koľko z minulosti
  ponechať. Priestor a čas sa spájajú **v jednej rekurentnej bunke** (konvolúcia vnútri brán), čo
  zodpovedá neseparabilite meškania (2.7).
* V implementácii PyG Temporal sa konvolúcia robí **iba na vstupe X<sub>t</sub>**, skrytý stav sa medzi
  uzlami nemieša. Informácia od susedov sa do stavu dostáva cez ich príznaky v každom kroku.

**Náš model okolo bunky** (`TGCNForecaster`):

*Tabuľka 3.3: Model okolo bunky TGCN (`TGCNForecaster`).*

| Časť | Voľba | Prečo |
|---|---|---|
| vstup | 22 príznakov uzla + naučiteľné vnorenie letiska (4 čísla) | zdieľané váhy + rôzna citlivosť letísk na počasie (2.2) |
| rekurencia | 1 × TGCN, 32 skrytých jednotiek, 24 krokov | malý model pre 6 uzlov a ~5 800 tréningových okien |
| výstup | MLP na každom uzle z H<sub>24</sub> → 3 horizonty | priama viachorizontová predikcia |
| strata | maskovaná L1 (MAE) na normalizovanom *y* | metrika je MAE; cieľ je šikmý (1.3), L1 je odolná voči chvostom |
| tréning | Adam [12] (lr 10⁻³, weight decay 10⁻⁴), dávka 64, orezanie gradientu 1,0, ReduceLROnPlateau, skoré zastavenie (trpezlivosť 8) podľa validačnej MAE | rovnaké pre všetky varianty |
| dávky | B okien = jeden nesúvislý graf s 6B uzlami | štandardný postup v PyG |

Model má **10 139 parametrov** (pre porovnanie: VARX má 3 168 × 18 = 57 024 koeficientov). Jeden beh
na CPU trvá 5–13 min pri štandardnom TGCN (medián 7 min) a 4–20 min pri TGCNSkip (medián 8,5 min zo všetkých 36 behov),
najlepšia epocha 6–22 (TGCN), resp. 5–27 (TGCNSkip) (`results/logs/C/`).

**Matice susednosti** (od B, 2.1): `chain` (reťazec zo zadania, 5 hrán), `dist` (Gaussovo jadro, σ =
501 km; rozpadne sa na {SEA, PDX} a {SFO, SJC, LAX, SAN}), `flights` (počet letov, takmer úplný graf,
SFO–SJC bez hrany) a **ablácia A = I** (prázdny graf, GCN pridá iba slučky → každé letisko vidí len
seba; model je 6 nezávislých GRU so zdieľanými váhami). Každý variant: 3 seedy (42, 43, 44).

**Ladenie hyperparametrov** (`src/models/tgcn/tune.py`, `tgcn_tuning.csv`). S rovnakým rozpočtom ako
CNN-LSTM (D) sme ladili hlavný model **TGCNSkip `flights`** (3.5): mriežka hidden {16, 32, 64} ×
dropout {0,1; 0,3} × lr {10⁻³; 3·10⁻⁴} = 12 konfigurácií, seed 42, hlavné rozdelenie, výber podľa
validačnej MAE; test sa nečítal. Ostatné hyperparametre (vnorenie, weight decay, dávka, trpezlivosť,
L = 24) ostali predvolené.

*Tabuľka 3.4: Ladenie TGCNSkip `flights`: validačná MAE 12 konfigurácií (výber).*

| hidden | dropout | lr | parametre | val. MAE (min) |
|---|---|---|---|---|
| **32** | **0,1** | **10⁻³** | **12 635** | **5,846** |
| 32 | 0,3 | 10⁻³ | 12 635 | 5,868 |
| 64 | 0,3 | 10⁻³ | 39 579 | 5,897 |
| 64 | 0,1 | 10⁻³ | 39 579 | 5,898 |
| 64 | 0,1 | 3·10⁻⁴ | 39 579 | 5,905 |
| … (ďalších 5) | | | | 5,95–5,98 |
| 16 | 0,3 | 3·10⁻⁴ | 4 539 | 6,060 |
| 16 | 0,1 | 3·10⁻⁴ | 4 539 | 6,076 |

* **Vyhrala predvolená konfigurácia**, takže sa nič nepretrénovalo a všetky výsledky v 3.4–3.8 platia.
  Varianty `chain` a `dist` aj štandardný TGCN bežia s tými istými predvolenými hodnotami, takže ich
  vzájomné porovnanie zostáva férové.
* **Model je na hyperparametre málo citlivý:** všetkých 12 konfigurácií leží v rozpätí 0,23 min,
  menej ako rozdiel medzi TGCNSkip a VARX (≈ 0,8 min, 3.5). Trojnásobok parametrov (hidden 64)
  nepomôže, 16 jednotiek už nestačí. Pri lr 3·10⁻⁴ trvá tréning ≈ 2× viac epoch bez zlepšenia.
* Ladenie je reprodukovateľné: predvolená konfigurácia dala 5,846 min, pôvodný beh s rovnakým seedom
  5,848 min. Časy v `tgcn_tuning.csv` sú merané pri 4 paralelných behoch a nie sú porovnateľné s
  časmi v 3.11.

## 3.4 TGCN na hlavnom teste

(obr. 3.1, 3.2, `C_main_by_horizon.csv`, `C_main_seeds.csv`,
`C_main_vs_baseline.csv`)

*Tabuľka 3.5: TGCN na hlavnom teste – MAE (min), priemer ± sm. odchýlka cez 3 seedy.*

| Model | Matica | h = 1 | h = 3 | h = 6 |
|---|---|---|---|---|
| persistence | – | 8,29 | 9,40 | 10,51 |
| sezónny + AR(1) | – | 7,53 | 7,88 | 8,19 |
| lineárny VARX | – | 6,76 | 7,52 | 8,31 |
| TGCN | `flights` | 6,65 ± 0,07 | 7,14 ± 0,04 | 7,62 ± 0,08 |
| TGCN | `dist` | 6,51 ± 0,07 | 7,00 ± 0,01 | 7,55 ± 0,06 |
| TGCN | `chain` | 6,68 ± 0,08 | 7,10 ± 0,04 | 7,57 ± 0,02 |
| TGCN | A = I | **6,05 ± 0,06** | **6,92 ± 0,03** | **7,50 ± 0,07** |

* **TGCN prekonáva všetky baseline** pri h = 3 a 6 v každom variante (oproti VARX −0,42 až −0,80 min,
  p<sub>DM</sub> < 0,002). Pri h = 1 je zlepšenie oproti VARX významné iba bez grafu (−0,74 min,
  CI −0,93; −0,55) a s `dist` (−0,29 min, p = 0,006).
* Výsledky sú stabilné: sm. odchýlka cez seedy je najviac 0,08 min, teda o rád menej ako rozdiely
  medzi variantmi. Tréning konverguje za 5–12 epoch (obr. 3.2); štandardný TGCN `flights` sa zastaví na
  validačnej MAE ≈ 6,2 min, A = I aj TGCNSkip klesnú pod 6,0 – rozdiel je viditeľný už pri tréningu,
  nie až na teste.
* **Štandardný TGCN je s každým grafom horší ako bez grafu.** Oproti A = I: `flights` +0,59 min
  (CI 0,41; 0,82), `dist` +0,46, `chain` +0,64 pri h = 1, všetko p < 0,001 (`C_main_tgcn_H3_ablacia.csv`).
  Priestorová informácia v tejto architektúre **škodí** – vysvetlenie je v 3.5.

![Obrázok 3.1](../results/figures/C/C1_mae_podla_horizontu.png)

*Obrázok 3.1: MAE modelov podľa horizontu: hlavný test (vľavo) a foldy Q1–Q4 (vpravo), 95 % CI.*

![Obrázok 3.2](../results/figures/C/C6_priebeh_treningu.png)

*Obrázok 3.2: Priebeh tréningu – validačná MAE podľa epochy (3 seedy, bod = najlepšia epocha).*

## 3.5 Oversmoothing a variant TGCNSkip

(obr. 3.3, `src/models/tgcn/model.py` – trieda `TGCNSkip`; `C_main_skip_vs_tgcn.csv`,
`C_main_graf_vs_identity.csv`)

**Príčina.** Vstup ide do brán TGCN *iba* cez grafovú konvolúciu. Pri normalizácii
D̂<sup>−1/2</sup>(A + I)D̂<sup>−1/2</sup> dostane vlastný uzol iba časť váhy (obr. 3.3a): pri `flights`
**0,28 v SFO a 0,29 v LAX** (najviac susedov s veľkou váhou), najviac 0,46 v SJC; pri `dist` 0,39–0,54,
pri `chain` 0,33–0,50. Vlastné minulé meškanie a vlastné počasie letiska sa zmiešajú so susedmi
a model ich už nevie oddeliť (**oversmoothing**). Najviac to vadí práve tam, kde je
účinok lokálny (2.2): pri silnom daždi je TGCN `flights` horší ako A = I o +2,7 min (CI 1,0; 4,4),
pri hmle o +1,1 min (h = 1). Graf `dist`, ktorý vlastnému uzlu necháva najviac váhy, škodí najmenej
(obr. 3.3b) – v súlade s vysvetlením.

**Úprava (naša, nie súčasť štandardného TGCN).** V `TGCNSkip` dostanú brány navyše vlastné príznaky
uzla bez konvolúcie: [GCN(X<sub>t</sub>, A) ‖ X<sub>t</sub> ‖ H<sub>t−1</sub>]. Rovnice GRU sú inak
rovnaké; parametrov je 12 635. Model tak oddelí „čo sa deje u mňa“ od „čo sa deje u susedov“.

*Tabuľka 3.6: TGCNSkip na hlavnom teste – MAE (min), priemer ± sm. odchýlka cez 3 seedy.*

| Matica | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| `flights` | **5,92 ± 0,06** | **6,82 ± 0,04** | 7,47 ± 0,07 |
| `dist` | 5,99 ± 0,04 | 6,85 ± 0,03 | 7,46 ± 0,06 |
| `chain` | 6,00 ± 0,06 | 6,86 ± 0,07 | **7,45 ± 0,07** |
| A = I | 6,07 ± 0,04 | 6,94 ± 0,05 | 7,52 ± 0,08 |

*Tabuľka 3.7: TGCNSkip mínus štandardný TGCN pri rovnakej matici – ΔMAE (min, 95 % CI), ensemble 3 seedov.*

| Matica | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| `flights` | **−0,72** (−0,95; −0,53) | −0,32 (−0,48; −0,19) | −0,16 (−0,25; −0,08) |
| `dist` | −0,52 (−0,65; −0,41) | −0,15 (−0,22; −0,08) | −0,10 (−0,16; −0,03) |
| `chain` | −0,69 (−0,85; −0,55) | −0,24 (−0,34; −0,15) | −0,13 (−0,23; −0,02) |
| A = I | +0,00 (−0,03; 0,03) | +0,02 (−0,02; 0,05) | +0,02 (−0,03; 0,06) |

* Skip zlepší **každý graf** pri každom horizonte (p<sub>DM</sub> ≤ 0,008), najviac hustý `flights` (obr. 3.3c).
  Po úprave sa znamienko prínosu grafu otočí: zo škody +0,46 až +0,64 min na zisk −0,06 až −0,13 min
  pri h = 1 (obr. 3.3b).
* **Pri A = I skip nemení nič** (p > 0,39). Zlepšenie teda nepochádza z väčšieho počtu parametrov,
  ale z toho, že sa vlastný signál letiska už nerozrieďuje – vysvetlenie cez oversmoothing platí.
* TGCNSkip `flights` je najlepší model kapitoly: oproti VARX **−0,87 min pri h = 1** (CI −1,06; −0,68),
  −0,73 pri h = 3, −0,86 pri h = 6 (všetko p<sub>DM</sub> < 10⁻⁴).

![Obrázok 3.3](../results/figures/C/C2_oversmoothing.png)

*Obrázok 3.3: Oversmoothing: (a) váha vlastného letiska v GCN, (b) prínos grafu oproti A = I, (c) prínos skip cesty (hlavný test, ΔMAE s 95 % CI).*

*Pre modely:* pri malom a hustom grafe treba v GNN zachovať vlastnú cestu uzla (skip/residual).
Rovnaký problém môže mať ConvLSTM: konvolúcia 5 × 5 tiež mieša bunku letiska s okolím, ale
konvolučné jadro má pre stredovú bunku vlastnú váhu, takže by ho mal mať v menšej miere.

## 3.6 Overenie hypotéz z analýzy (hlavný test)

(`C_main_tgcnskip_H2_matice.csv`, `C_main_tgcnskip_H3_ablacia.csv`, `C_main_tgcnskip_H4_SFO_dazd.csv`;
TGCNSkip, ensemble 3 seedov)

*Tabuľka 3.8: Overenie hypotéz H2–H4, H7 a H8 na hlavnom teste (TGCNSkip).*

| # | Hypotéza (2.11) | Výsledok | Verdikt |
|---|---|---|---|
| H2 | `flights` ≥ `dist`, `chain` | h = 1: `flights` lepší o −0,07 min oproti `dist` (CI −0,11; −0,02) aj `chain` (−0,07; p<sub>DM</sub> ≈ 0,02). h = 3, 6: matice nerozlíšiteľné, `flights` nikde nie je horší | **platí** (pri h = 1 lepší, pri h = 3–6 rovnaký) |
| H3 | graf vs. A = I: malý celkový rozdiel, prínos hlavne pri počasí | celkovo graf pomáha pri h = 1 (−0,13; CI −0,19; −0,08) a h = 3 (−0,11), pri h = 6 nie (p = 0,45). Prínos je **za Jasna** (−0,21 min, p < 0,001) a pri hmle h = 1 (−0,21); pri daždi nevýznamný | **malý rozdiel platí; „hlavne pri počasí“ neplatí** |
| H4 | priestor pomôže LAX, SAN pri daždi v SFO, h = 3–6 | ΔMAE −0,24 až +0,31 min, všetky CI obsahujú 0 (74–89 hodín) | **nepotvrdená** |
| H7 | malé zlepšenie oproti VARX | −0,73 až −0,87 min (≈ 10–13 %) | **platí** |
| H8 | o snehu sa nedá rozhodnúť | pozri 3.8: sneh iba v teste Q1, v tréningu 0 hodín | **platí** |

Výsledok H3 zapadá do zistenia 4 z kapitoly 2: meškania letísk sa hýbu spolu hlavne cez **spoločný
šok** celej siete (36 % rozptylu anomálií). Graf letov prenáša práve tento celosieťový stav – preto
pomáha za Jasna a na krátky horizont – ale lokálny účinok počasia (dážď v SFO) je vlastnosťou uzla
a model ho berie z vlastných príznakov letiska, nie od susedov.

## 3.7 Výsledky po počasí a letiskách (hlavný test)

(obr. 3.4, 3.5, `C_main_by_weather.csv`, `C_main_by_airport.csv`;
ensemble 3 seedov)

**MAE (min) podľa počasia v cieľovej hodine** (v zátvorke 95 % blokový bootstrap po dňoch):

*Tabuľka 3.9: MAE (min) podľa počasia v cieľovej hodine, hlavný test, ensemble 3 seedov.*

| Kategória (n, h = 1) | h | VARX | TGCN `flights` | TGCN A = I | TGCNSkip `flights` |
|---|---|---|---|---|---|
| Jasno (5 331) | 1 | 6,45 (6,1–6,8) | 6,11 (5,7–6,6) | 5,70 (5,3–6,1) | **5,55 (5,2–5,9)** |
|  | 6 | 7,86 (7,3–8,5) | 7,02 (6,4–7,8) | 6,97 (6,4–7,7) | **6,88 (6,3–7,6)** |
| Dážď slabý (605) | 1 | 7,90 (6,8–9,0) | 8,00 (6,7–9,3) | **6,80 (5,9–7,7)** | 6,94 (6,0–7,9) |
|  | 6 | 9,92 (8,4–11,5) | 9,22 (7,5–11,1) | **8,87 (7,3–10,5)** | 9,05 (7,4–10,8) |
| Dážď stredný/silný (113) | 1 | 9,86 (8,1–11,8) | 11,91 (9,4–14,7) | 9,26 (7,2–11,6) | **9,08 (7,2–11,2)** |
|  | 6 | **14,15 (9,5–19,4)** | 15,01 (9,9–20,7) | 14,63 (9,4–20,7) | 14,48 (9,3–20,2) |
| Hmla (546) | 1 | 7,88 (5,7–10,8) | 8,84 (5,9–13,1) | 7,56 (5,0–11,4) | **7,35 (4,8–11,1)** |
|  | 6 | 9,67 (6,4–14,6) | 9,58 (6,0–15,2) | **9,12 (5,6–14,5)** | 9,28 (5,7–14,8) |

* **H1 (časť):** chyba rastie s intenzitou počasia u všetkých modelov – Jasno 5,6, slabý dážď 6,9,
  hmla 7,4, silný dážď 9,1 min (TGCNSkip, h = 1). Silný dážď je najťažší a pri h = 6 ho nijaký model
  nepredpovie lepšie ako VARX (113 hodín, intervaly široké).
* Zlepšenie neurónových modelov oproti VARX je **najväčšie za Jasna** (−0,9 až −1,0 min); pri počasí
  menšie a pri h = 6 pri silnom daždi žiadne.

*Tabuľka 3.10: MAE (min) podľa letiska, hlavný test.*

| Letisko | VARX h = 1 | TGCNSkip `flights` h = 1 | VARX h = 6 | TGCNSkip `flights` h = 6 |
|---|---|---|---|---|
| SEA | 6,62 | 6,18 | 8,12 | 7,57 |
| PDX | 7,81 | 6,68 | 8,13 | 7,54 |
| SFO | 7,17 | 6,38 | 10,70 | 9,36 |
| SJC | 7,64 | 6,15 | 8,96 | 7,82 |
| LAX | 5,01 | **4,46** | 6,03 | **5,37** |
| SAN | 6,57 | 5,57 | 7,97 | 6,82 |

* Najťažšie je **SFO pri h = 6** (9,36 min) – letisko s najväčším meškaním a najsilnejším účinkom
  dažďa (2.2). Najľahšie je LAX (veľa letov na hodinu → stabilný priemer).
* Štandardný TGCN `flights` je na SFO pri h = 1 horší ako VARX (8,27 vs. 7,17): SFO má najväčší
  stupeň v grafe letov, takže oversmoothing ho zasiahne najviac (vlastná váha 0,28, obr. 3.3a). TGCNSkip to
  odstráni (6,38; obr. 3.4).

![Obrázok 3.4](../results/figures/C/C4_mae_podla_letisk.png)

*Obrázok 3.4: MAE podľa letiska, hlavný test.*

**Príklad: dážď v SFO 21. 11. 2018** (obr. 3.5 hore, h = 1). Počas dažďa vyskočí meškanie z ≈ 5 na 60–110 min.
Všetky modely nárast zachytia s oneskorením ≈ 1–2 h (počasie aj meškanie vidia až po tom, čo nastali)
a **podhodnotia vrchol**: TGCNSkip ≈ 65 min, VARX ≈ 60 min, štandardný TGCN `flights` iba ≈ 46 min –
jeho predikcia SFO je „pritiahnutá“ k susedom, kde nepršalo. Takto vyzerá oversmoothing na
jednotlivej udalosti. Mimo dažďa sú všetky modely blízko skutočnosti.

![Obrázok 3.5](../results/figures/C/C5_priklad_sfo.png)

*Obrázok 3.5: SFO pri daždi 20.–23. 11. 2018: skutočné meškanie a predikcie; (a) h = 1, štandardný TGCN vs. TGCNSkip a VARX, (b) h = 3, graf vs. mriežkové modely.*

**Systematické podhodnocovanie** (`C_main_by_horizon.csv`, stĺpec `bias` = priemer ŷ − y). Všetky
neurónové modely predikujú v priemere o 3–4 min menej, než je skutočnosť, baseline oveľa menej:

*Tabuľka 3.11: Priemer chyby (bias, min) na hlavnom teste.*

| Model (hlavný test, priemer 3 seedov) | bias h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| sezónny + AR(1) | −0,17 | −0,29 | −0,40 |
| lineárny VARX | −0,74 | −1,06 | −1,40 |
| TGCN `flights` | −2,97 | −3,14 | −3,40 |
| TGCNSkip `flights` | −2,70 | −3,61 | −3,93 |
| CNN-LSTM E1 (D) | −2,98 | −3,52 | −3,91 |

Nejde o chybu implementácie, ale o dôsledok **stratovej funkcie a tvaru cieľa**:

* Cieľ je silne **pravostranne zošikmený**: na hlavnom teste je priemer 7,9 min, medián 3,9 min, šikmosť 3,7
  (na celom roku 7,3 / 4,2 / 2,7, 1.3). Väčšinu hodín je meškanie malé, zriedka extrémne (dážď v SFO: 60–110 min).
* TGCN minimalizuje **L1**, ktorej optimom je **podmienený medián**, nie priemer; pri šikmom rozdelení
  je medián pod priemerom, takže priemerná chyba je záporná. CNN-LSTM a ConvLSTM minimalizujú
  **Huberovu stratu** [11] s δ = 1 na normalizovanom cieli, teda ≈ σ<sub>y</sub> = 12,4 min. Pod touto
  hranicou je ≈ 86 % chýb, kde je strata kvadratická; jej optimum preto leží **medzi priemerom a
  mediánom**. K mediánu ju ťahá práve chvost rozdelenia: veľké chyby (vrcholy meškania) sú v lineárnej
  časti straty a vážia rovnako ako pri L1. Výsledný bias je takmer rovnaký ako pri čistej L1
  (h = 3: CNN-LSTM −3,52, TGCNSkip −3,61 min). VARX a sezónne baseline sa odhadujú cez MSE
  (optimum = priemer), preto majú bias blízko nuly.
* Overenie (hlavný test, priemer predikcií 3 seedov, h = 1 / 3 / 6):

  *Tabuľka 3.12: Medián chyby, podiel nadhodnotených hodín a MAE po posune predikcií o priemerný bias (hlavný test).*

  | Model | medián chyby (min) | nadhodnotené hodiny | MAE → po posune predikcií o priemerný bias nahor |
  |---|---|---|---|
  | TGCNSkip `flights` (L1) | −0,73 / −1,11 / −1,22 | 44 / 42 / 42 % | 5,89 → 6,11 / 6,78 → 7,06 / 7,41 → 7,72 |
  | CNN-LSTM E1 (Huber, D) | −0,55 / −0,85 / −0,92 | 47 / 44 / 44 % | 6,43 → 6,76 / 6,86 → 7,19 / 7,39 → 7,78 |

  Medián chyby je blízko nuly a obidva modely nadhodnotia takmer polovicu hodín – okolo mediánu
  predikujú takmer nestranne. MAE je najnižšia pri posune o **medián** chyby (zlepšenie iba 0,02–0,09
  min); posun o celý priemerný bias ju **zhorší** o 0,2–0,4 min. Z pohľadu metriky MAE je teda
  podhodnocovanie správne správanie, nie nedostatok. Posun je tu pre jednoduchosť odhadnutý priamo na
  teste; korektnejšie by bolo odhadnúť ho na validácii, na závere to však nič nemení.
* Cena je na **vrcholoch**: model, ktorý mieri na medián, systematicky podhodnotí veľké meškania
  (príklad SFO vyššie), čo sa prejaví vyššou RMSE. Ak by úlohou bolo odhadnúť priemerné meškanie
  (napr. súčet meškaní na plánovanie), treba stratu MSE alebo kvantilovú stratu pre vyšší kvantil –
  za cenu vyššej MAE.

*Pre záver (s D):* bias neurónových modelov a baseline sa nedá porovnávať priamo, lebo optimalizujú
iné štatistiky. Pri porovnaní modelov zostávame pri MAE (metrika úlohy), bias uvádzame ako vlastnosť
stratovej funkcie.

## 3.8 Foldy a hodnotenie po počasí vrátane snehu

(obr. 3.1 vpravo, obr. 3.6, `C_folds_*.csv`; TGCNSkip `flights`
a A = I, každý fold 3 seedy, testy 4 štvrťrokov spojené –
40 405 platných letisko-hodín na horizont; v každom folde tréning obsahuje aj neskoršie mesiace, 1.7)

*Tabuľka 3.13: Foldy Q1–Q4 spolu – MAE (min); pri TGCNSkip priemer ± sm. odchýlka cez 3 seedy.*

| Model | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| sezónny + AR(1) | 7,35 | 7,62 | 7,80 |
| lineárny VARX | 6,59 | 7,13 | 7,63 |
| TGCNSkip A = I | 5,77 ± 0,02 | 6,65 ± 0,05 | 7,06 ± 0,05 |
| **TGCNSkip `flights`** | **5,71 ± 0,01** | **6,54 ± 0,02** | **6,96 ± 0,02** |

* Výsledky z hlavného testu sa potvrdzujú na celom roku: TGCNSkip `flights` je lepší ako VARX
  o −0,91 / −0,64 / −0,71 min (p<sub>DM</sub> < 10⁻⁴).
* **Graf pomáha pri všetkých horizontoch** (oproti A = I −0,06 / −0,11 / −0,09 min, CI pod nulou).
  Na hlavnom teste bol rozdiel pri h = 6 nevýznamný; so 6× viac hodinami je malý, ale preukázateľný.
  Prínos grafu je za Jasna (−0,06 až −0,11, p < 0,001), pri hmle h = 1 (−0,14; CI −0,23; −0,05)
  a pri silnom daždi h = 1 (−0,23; CI −0,43; −0,02) – pri ostatných kombináciách intervaly obsahujú 0.
  Na hodinu je teda prínos grafu pri h = 1 najväčší pri silnom daždi a hmle, pri h = 3–6 je
  preukázateľný už iba za Jasna (`C_folds_tgcnskip_H3_ablacia.csv`).
* **H4 sa nepotvrdila ani tu:** LAX pri daždi v SFO graf nepomôže (+0,24; p = 0,07), SAN mierne
  pomôže iba pri h = 1 (−0,22; CI −0,45; 0,01) – hranične, 243 hodín.

*Tabuľka 3.14: Foldy Q1–Q4 podľa počasia – MAE (min) s 95 % CI (ensemble 3 seedov) a rozdiel TGCNSkip `flights` − VARX.*

| Kategória (n) | h | VARX | TGCNSkip `flights` | ΔMAE (CI) |
|---|---|---|---|---|
| Jasno (35 752) | 1 | 6,47 (6,3–6,6) | **5,57** (5,4–5,7) | −0,90 (−0,95; −0,85) |
| | 6 | 7,47 (7,3–7,7) | **6,74** (6,5–7,0) | −0,74 (−0,84; −0,65) |
| Dážď slabý (2 634) | 1 | 7,24 (6,8–7,7) | **6,17** (5,8–6,6) | −1,06 (−1,32; −0,83) |
| | 6 | 8,47 (7,8–9,1) | **7,74** (7,1–8,4) | −0,73 (−0,95; −0,50) |
| Dážď stredný/silný (301) | 1 | 9,02 (8,0–10,2) | 8,46 (7,4–9,7) | −0,56 (−1,33; 0,14) |
| | 6 | 12,11 (9,9–15,0) | 12,42 (10,1–15,3) | +0,31 (−0,58; 1,15) |
| Hmla (1 657) | 1 | 7,45 (6,4–8,7) | **6,44** (5,4–8,0) | −1,01 (−1,30; −0,70) |
| | 6 | 8,89 (7,5–10,8) | **8,41** (6,9–10,4) | −0,47 (−0,78; −0,20) |
| Sneh (61) | 1 | 8,85 (6,9–11,2) | 9,20 (7,0–11,8) | +0,35 (−0,34; 1,04) |
| | 3 | **9,59** (7,7–11,8) | 10,56 (8,8–12,5) | +0,97 (0,24; 1,53) |
| | 6 | **9,88** (8,2–11,2) | 10,98 (9,3–12,3) | +1,10 (0,42; 1,93) |

* **H1:** poradie obťažnosti je rovnaké ako na hlavnom teste – Jasno < slabý dážď < hmla < silný
  dážď ≈ sneh. TGCN zlepšuje predikciu za Jasna, pri slabom daždi a hmle o 0,5–1,1 min; **pri silnom
  daždi nie je od VARX rozlíšiteľný** pri žiadnom horizonte (≈ 300 hodín, intervaly široké).
* **Sneh (H8): TGCN je pri h = 3 a 6 horší ako VARX** o ≈ 1 min (CI nad nulou). Príčina je v
  rozdelení: sneh je iba vo februári, teda iba v teste foldu Q1, a **tréning foldu Q1 neobsahuje ani
  jednu hodinu snehu** (`A4_kategorie_v_rozdeleniach.csv`). Model nikdy nevidel príznak `wc_sneh`
  aktívny a nevie, ako naň reagovať; lineárny VARX z toho vychádza o niečo lepšie len preto, že
  nelineárny model mimo tréningových dát extrapoluje horšie. Pri 61 hodinách a 2 letiskách (SEA, PDX)
  ide o **záver o rozdelení dát, nie o snehu** – H8 platí: o účinku snehu na presnosť modelov sa
  z dát 2018 rozhodnúť nedá.

*Pre modely:* ConvLSTM a CNN-LSTM budú mať pri snehu rovnaký problém; v záverečnom porovnaní treba
sneh uvádzať iba s týmto upozornením.

![Obrázok 3.6](../results/figures/C/C3_mae_podla_pocasia.png)

*Obrázok 3.6: MAE podľa počasia na foldoch Q1–Q4 (95 % CI).*

## 3.9 TGCN: výhody a obmedzenia

**Výhody**

* **Explicitná topológia:** priestorovú štruktúru zadávame maticou, takže vieme priamo testovať,
  *ktorý* mechanizmus prevláda (vzdialenosť vs. lety, H2) a či priestor vôbec pomáha (A = I).
* **Málo parametrov** (10–13 tisíc), zdieľané medzi letiskami; rýchly tréning na CPU, stabilný
  medzi seedmi (sm. odch. ≤ 0,08 min).
* Priestor a čas sa spájajú v jednej bunke, čo zodpovedá neseparabilite meškania (2.7).

**Obmedzenia**

* **Iba 6 uzlov:** priestorovej informácie je málo a pri hustom grafe konvolúcia rozriedi vlastný
  signál uzla (oversmoothing, 3.5). Štandardný TGCN z PyG Temporal bez úpravy priestor nevyužije.
* **Statický graf:** matica je rovnaká v každej hodine, hoci počet letov aj smer šírenia frontov sa
  menia (advekcia sever → juh, 2.6). Symetrická matica nevie zachytiť smer.
* **Konvolúcia iba na vstupe:** skrytý stav sa medzi uzlami nemieša; dlhšie oneskorené šírenie
  (napr. front zo SFO do SAN o 13 h) musí model zachytiť cez vstupy v okne L.
* **Graf nevidí počasie mimo letísk** – na rozdiel od mriežky (variant E2) nevie, že sa blíži front,
  kým nedorazí na niektoré letisko.

## 3.10 ConvLSTM: ako pracuje s priestorom a časom

(`src/models/convlstm/model.py`, Keras 3 [4] `ConvLSTM2D`; Shi a kol. [22])

ConvLSTM je LSTM [10], v ktorom sú násobenia maticou nahradené **konvolúciou**. Vstup
X<sub>t</sub> aj skrytý stav H<sub>t</sub> sú mapy [17 × 9 × kanály]:

  i<sub>t</sub>, f<sub>t</sub>, o<sub>t</sub> = σ( W<sub>x</sub> ∗ X<sub>t</sub> + W<sub>h</sub> ∗ H<sub>t−1</sub> + b )  
  C<sub>t</sub> = f<sub>t</sub> ⊙ C<sub>t−1</sub> + i<sub>t</sub> ⊙ tanh( W<sub>xc</sub> ∗ X<sub>t</sub> + W<sub>hc</sub> ∗ H<sub>t−1</sub> + b<sub>c</sub> )  
  H<sub>t</sub> = o<sub>t</sub> ⊙ tanh( C<sub>t</sub> )

* **Priestor:** konvolúcia jadrom k × k spája bunku s jej okolím. Susedstvo je dané **mriežkou**
  (geografickou blízkosťou), nie letovou sieťou – obdoba matice `dist`, nie `flights`.
* **Čas:** pamäťová bunka C<sub>t</sub> s bránami, ako v LSTM.
* **Rozdiel oproti TGCN:** konvolúcia je aj na **skrytom stave** (W<sub>h</sub> ∗ H<sub>t−1</sub>),
  takže sa informácia medzi bunkami šíri v každom kroku aj cez pamäť. Front, ktorý sa presúva zo
  severu na juh (2.6), sa môže v stave „posúvať“ po mape, aj keď ešte nedorazil na letisko.
* **Rozdiel oproti CNN-LSTM (D):** CNN-LSTM najprv zhrnie každú hodinovú mapu do vektora (priestor)
  a až potom ich spracuje LSTM (čas) – priestor a čas sú **oddelené**. ConvLSTM ich spája v jednej
  bunke, čo zodpovedá neseparabilite meškania (2.7).

**Náš model** (`build_model`):

*Tabuľka 3.15: Model ConvLSTM (`build_model`).*

| Časť | Voľba | Prečo |
|---|---|---|
| vstup | okno 24 h mriežky E1 (23 kanálov) alebo E2 (32 kanálov), škálované RMS z tréningu bez centrovania | bunky bez letiska/stanice ostanú presne 0 |
| rekurencia | 2 × ConvLSTM2D, 32 filtrov, jadro 5 × 5, `padding="same"` | SFO a LAX sú ≈ 4 bunky od seba; dve vrstvy 5 × 5 ich spoja už v jednom kroku, ďalej sa informácia šíri cez stav |
| výstup | Dropout → Conv2D(3, 1 × 1) = mapa predikcií [17 × 9 × 3] → výber 6 buniek letísk (`grid_index.json`) | priama viachorizontová predikcia, strata iba na letiskách |
| strata | Huberova strata s maskou platných hodín, normalizované *y* | rovnako ako CNN-LSTM (D) |
| tréning | Adam (lr 10⁻³, orezanie gradientu 1,0), dávka 64, ReduceLROnPlateau (×0,5 po 3 epochách), skoré zastavenie (trpezlivosť 8) s návratom k najlepším váham | rovnako ako CNN-LSTM (D) |

Model má pri predvolenej konfigurácii **≈ 381 tisíc parametrov (E1) / 410 tisíc (E2)** – 30× viac ako
TGCN (vybraná konfigurácia E2 po ladení má 222 tisíc, 3.11), väčšinu tvoria jadrá
5 × 5 v bránach. Výpočtovo je to najťažší model: každú z 24 hodín počíta 2 vrstvy × 4 brány konvolúcie
cez celú mapu. Na CPU (8 jadier) trvá jedna dávka desiatky sekúnd, preto ladenie aj finálne behy bežia
na GPU (Kaggle, notebook `notebooks/03_convlstm_gpu.ipynb`); kód je rovnaký.

**Ladenie** (`src/models/convlstm/tune.py`, `convlstm_tuning.csv`): rovnaký postup ako D – predvolená
konfigurácia + 11 náhodných z mriežky depth {1, 2} × filtre {16, 32, 64} × jadro {3, 5} × dropout
{0,2; 0,4} × lr {10⁻³; 3·10⁻⁴}, pre E1 aj E2, seed 42, hlavné rozdelenie, výber podľa validačnej MAE.
Finálne behy: E1, E2 × hlavné rozdelenie + Q1–Q4 × 3 seedy = 30 behov, každý variant so svojou
najlepšou konfiguráciou (`train.py --tuned`).

Výsledok ladenia (validačná MAE, min; výber):

*Tabuľka 3.16: Ladenie ConvLSTM: validačná MAE (min), výber konfigurácií.*

| Variant | hĺbka | filtre | jadro | dropout | lr | parametre | val. MAE |
|---|---|---|---|---|---|---|---|
| **E1** | **2** | **32** | **5** | **0,2** | **10⁻³** | **381 155** | **6,234** |
| E1 | 2 | 16 | 3 | 0,2 | 10⁻³ | 41 075 | 6,338 |
| E1 | 1 | 16 | 3 | 0,4 | 3·10⁻⁴ | 22 579 | 6,342 |
| E1 | 2 | 16 | 5 | 0,2 | 3·10⁻⁴ | 113 779 | 6,720 (najhoršia) |
| **E2** | **1** | **64** | **3** | **0,2** | **3·10⁻⁴** | **221 635** | **6,300** |
| E2 | 1 | 32 | 3 | 0,2 | 3·10⁻⁴ | 73 955 | 6,329 |
| E2 | 2 | 32 | 5 | 0,2 | 10⁻³ | 409 955 | 6,333 (predvolená) |
| E2 | 2 | 16 | 3 | 0,2 | 3·10⁻⁴ | 46 259 | 6,633 (najhoršia) |

* Pre E1 vyhrala predvolená konfigurácia, pre E2 menšia (1 vrstva, jadro 3 × 3). Pri E2 sú však prvé
  štyri konfigurácie v rozpätí 0,03 min, výber je teda v rámci šumu.
* ConvLSTM je na hyperparametre **citlivejší ako TGCN** (rozpätie ≈ 0,5 min vs. 0,23 min) a nie je
  jasný trend: menší model (16 filtrov, 3 × 3, 41 tis. parametrov) je takmer rovnako dobrý ako
  predvolený s 381 tis.
* **Rýchle preučenie:** najlepšia epocha je väčšinou 3.–4. (TGCNSkip `flights` medián 11.), potom validačná MAE
  rastie a skoré zastavenie skončí po 11–12 epochách. Pri seede 43 (hlavné rozdelenie aj Q4 – majú ten
  istý tréning) bola najlepšia už 1. epocha. Pri ≈ 5 800 tréningových oknách a stovkách tisíc
  parametrov je to očakávané; CNN-LSTM od D sa správa podobne (najlepšia epocha 4–7).

**E1 vs. E2 (H5).** E1 nesie tú istú informáciu ako vstup TGCN; E2 pridáva počasie zo staníc mimo
letísk. Rozdiel E2 − E1 je preto pre ConvLSTM obdobou ablácie A = I pri TGCN: meria, či priestorová
informácia **navyše** pomáha. Pri CNN-LSTM (D) bol E2 horší (MAE 6,74 / 7,10 / 7,66 vs. 6,43 / 6,86 /
7,39 min). Pre ConvLSTM to vyhodnocuje 3.11.

## 3.11 Porovnanie ConvLSTM, TGCN a CNN-LSTM

(`C_main_by_horizon.csv`, `C_folds_by_horizon.csv`, `C_folds_by_weather.csv`, `C_folds_by_airport.csv`,
`C_main_seeds.csv`, `C_folds_seeds.csv`, obr. 3.5; párové testy cez `pairwise_table`)

*Poznámka k číslam:* od 3.11 uvádzame MAE **z priemeru predikcií 3 seedov** (ensemble), rovnako ako
tabuľky `C_*_by_horizon` a párové testy. Tabuľky v 3.4–3.5 uvádzajú **priemer MAE jednotlivých seedov**
± sm. odchýlku (`C_*_seeds`), preto tam má TGCNSkip `flights` 5,92 / 6,82 / 7,47 a tu 5,89 / 6,78 / 7,41.
Priemer predikcií je vždy o niečo lepší, lebo náhodné chyby seedov sa čiastočne vyrušia; poradie modelov
sa tým nemení.

*Tabuľka 3.17: Porovnanie modelov – MAE (min), priemer predikcií 3 seedov.*

| Model | vstup | parametre | hlavný test h = 1 / 3 / 6 | foldy Q1–Q4 h = 1 / 3 / 6 |
|---|---|---|---|---|
| lineárny VARX (A) | 6 × 22 | 57 024 | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **TGCNSkip `flights`** | graf | 12 635 | **5,89 / 6,78 / 7,41** | **5,67 / 6,50 / 6,92** |
| ConvLSTM E1 | mriežka | 381 155 | 6,35 / 7,05 / 7,51 | 6,16 / 6,80 / 7,22 |
| ConvLSTM E2 ¹ | mriežka | 221 635 | 6,51 / 7,09 / 7,65 | 6,30 / 6,82 / 7,18 |
| CNN-LSTM E1 (D) | mriežka | 92 178 | 6,43 / 6,86 / 7,39 | 6,30 / 6,68 / 7,10 |
| CNN-LSTM E2 (D) | mriežka | 94 770 | 6,74 / 7,10 / 7,66 | 6,50 / 6,79 / 7,15 |

¹ Pre ConvLSTM vyhrali v ladení (3.10) pre E1 a E2 **iné konfigurácie**: E1 2 vrstvy, 32 filtrov,
jadro 5 × 5, lr 10⁻³; E2 1 vrstva, 64 filtrov, jadro 3 × 3, lr 3·10⁻⁴ – preto má E2 menej parametrov.
Pri CNN-LSTM vyhrala pre oba varianty rovnaká (predvolená) konfigurácia.

*Tabuľka 3.18: Párové rozdiely ΔMAE = A − B (min, foldy, 95 % CI, Diebold–Mariano).*

| A − B | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| ConvLSTM E1 − VARX | −0,43 (−0,48; −0,38) | −0,34 (−0,40; −0,28) | −0,42 (−0,50; −0,34) |
| ConvLSTM E1 − TGCNSkip | +0,48 (0,44; 0,52) | +0,30 (0,25; 0,35) | +0,30 (0,23; 0,37) |
| ConvLSTM E1 − CNN-LSTM E1 | −0,15 (−0,18; −0,11) | +0,12 (0,08; 0,16) | +0,12 (0,07; 0,19) |
| ConvLSTM E2 − ConvLSTM E1 | +0,14 (0,12; 0,17) | +0,02 (−0,01; 0,05), p<sub>DM</sub> = 0,37 | −0,04 (−0,09; 0,00), p<sub>DM</sub> = 0,02 |

Ostatné rozdiely majú p<sub>DM</sub> < 0,001. Na hlavnom teste
vychádzajú rovnaké znamienka, iba so širšími intervalmi (ConvLSTM − TGCNSkip pri h = 6: +0,10, CI
−0,02; 0,22; ConvLSTM − CNN-LSTM pri h = 1: −0,08, p = 0,06).

* **Všetky tri neurónové modely prekonajú VARX** pri každom horizonte, na hlavnom teste aj na foldoch.
* **TGCNSkip je najlepší** pri všetkých horizontoch na foldoch (o 0,3–0,5 min pred ConvLSTM, o 0,2–0,6
  min pred CNN-LSTM), s 30× menej parametrami ako ConvLSTM. Pri h = 6 na hlavnom teste sú TGCNSkip,
  ConvLSTM a CNN-LSTM v rámci 0,1 min – čím ďalší horizont, tým menej záleží na architektúre a tým viac
  na sezónnom profile.
* **ConvLSTM vs. CNN-LSTM:** na foldoch je ConvLSTM lepší pri h = 1, CNN-LSTM pri h = 3 a 6 (na hlavnom
  teste je rozdiel pri h = 1 nevýznamný, p = 0,06). Možné vysvetlenie, ktoré sme netestovali:
  spojenie priestoru a času v jednej bunke (ConvLSTM) môže pomáhať pri krátkom horizonte, kde
  rozhodujú posledné hodiny, a jednoduchší CNN-LSTM s menej parametrami môže byť pri dlhšom
  horizonte stabilnejší.
* **Stabilita:** ConvLSTM E1 má na hlavnom teste sm. odchýlku cez seedy až 0,41 min pri h = 1 (seed 43
  sa zastavil po 1. epoche), TGCNSkip 0,06 a CNN-LSTM 0,12. Na foldoch je rozptyl ConvLSTM ≤ 0,11 min.
  Ensemble 3 seedov tento rozptyl tlmí, preto porovnávame priemer predikcií.

**Po počasí** (foldy, MAE min, v zátvorke 95 % blokový bootstrap po dňoch):

*Tabuľka 3.19: MAE (min) podľa počasia, foldy, 95 % blokový bootstrap po dňoch – tri modely a VARX.*

| Kategória (n, h = 1) | h | VARX | TGCNSkip | ConvLSTM E1 | CNN-LSTM E1 |
|---|---|---|---|---|---|
| Jasno (35 752) | 1 | 6,47 (6,3–6,6) | **5,57 (5,4–5,7)** | 6,04 (5,9–6,2) | 6,18 (6,0–6,3) |
|  | 6 | 7,47 (7,3–7,7) | **6,74 (6,5–7,0)** | 7,05 (6,9–7,3) | 6,92 (6,7–7,1) |
| Dážď slabý (2 634) | 1 | 7,24 (6,8–7,7) | **6,17 (5,8–6,6)** | 6,83 (6,5–7,3) | 6,89 (6,5–7,3) |
|  | 6 | 8,47 (7,8–9,1) | **7,74 (7,1–8,4)** | 7,98 (7,4–8,6) | 7,90 (7,3–8,6) |
| Dážď stredný/silný (301) | 1 | 9,02 (8,0–10,2) | **8,46 (7,4–9,7)** | 9,42 (8,1–10,9) | 9,54 (8,1–11,1) |
|  | 6 | **12,11 (9,9–15,0)** | 12,42 (10,1–15,3) | 12,12 (9,7–15,2) | 12,51 (10,1–15,5) |
| Hmla (1 657) | 1 | 7,45 (6,4–8,7) | **6,44 (5,4–8,0)** | 6,99 (6,0–8,5) | 7,33 (6,2–8,8) |
|  | 6 | 8,89 (7,5–10,8) | **8,41 (6,9–10,4)** | 8,51 (7,1–10,5) | 8,60 (7,1–10,5) |
| Sneh (61) | 1 | **8,85 (6,9–11,2)** | 9,20 (7,0–11,8) | 9,54 (7,6–11,7) | 10,49 (7,7–13,5) |
|  | 6 | **9,88 (8,2–11,2)** | 10,98 (9,3–12,3) | 10,94 (9,5–12,0) | 10,84 (8,9–12,0) |

* Poradie TGCNSkip < ConvLSTM ≈ CNN-LSTM < VARX platí v jasne, pri slabom daždi aj v hmle.
* Pri **strednom/silnom daždi a h = 6** sú všetky modely na úrovni VARX (12,1–12,5 min) – pri 300
  hodinách a vrcholoch 60–110 min sa 6 h dopredu nedá predpovedať, kedy dážď udrie (3.7).
* **Sneh** (61 h, iba SEA a PDX v Q1): všetky neurónové modely sú horšie ako VARX, mriežkové rovnako
  ako graf. Potvrdzuje to, že ide o vlastnosť rozdelenia dát (v tréningu Q1 nie je sneh), nie
  architektúry (H8, 3.8).
* Po letiskách (foldy, h = 3) je TGCNSkip najlepší na všetkých 6 letiskách; najväčší rozdiel TGCNSkip
  vs. ConvLSTM je v **SFO** (6,75 vs. 7,31 min), kde je aj najviac dažďa.

**Príklad SFO** (obr. 3.5 dole, h = 3, 21. 11. 2018): pri vrchole 111 min predikujú TGCNSkip ≈ 50, VARX ≈ 49,
ConvLSTM ≈ 45 a CNN-LSTM ≈ 44 min; všetky nárast zachytia s oneskorením 2–3 h. Najvyšší vrchol
v okne dosiahne CNN-LSTM (≈ 65 min). ConvLSTM je počas celého dňa najviac „vyhladený“ – zodpovedá to
konvolúcii 5 × 5 (ConvLSTM E1), ktorá mieša bunku SFO s okolím (obdoba oversmoothingu TGCN, 3.5, ale slabšia vďaka
tomu, že vlastná bunka má v jadre samostatnú váhu).

**E1 vs. E2 – prínos počasia mimo letísk (H5).** Pri ConvLSTM aj CNN-LSTM je E2 **horší alebo rovnaký**
ako E1:

*Tabuľka 3.20: Rozdiel E2 − E1 (ΔMAE, min, foldy) pre oba mriežkové modely.*

| E2 − E1 (foldy) | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| ConvLSTM | +0,14 (0,12; 0,17) | +0,02 (n. s.) | −0,04 (CI −0,09; 0,00) |
| CNN-LSTM (D) | +0,20 (0,16; 0,23) | +0,11 (0,07; 0,15) | +0,05 (0,00; 0,11) |

Ani po počasí E2 nepomôže: pri ConvLSTM a slabom daždi je rozdiel +0,12 (h = 1) až −0,04 min (h = 6,
n. s.), pri strednom/silnom daždi a h = 6 dokonca +0,69 min (CI 0,15; 1,21).

*Pozor pri ConvLSTM:* E1 a E2 majú inú vybranú konfiguráciu (pozn. ¹), takže rozdiel E2 − E1 mieša
vstup s architektúrou. Čisté porovnanie dáva ladenie pri **rovnakej** (predvolenej) architektúre:
validačná MAE E1 6,23 vs. E2 6,33 min – E2 **nie je lepší** ani tam. Ide o jeden seed a rozdiel je
v rámci rozptylu seedov (validačná MAE ConvLSTM E1 pri seedoch 42–44: 6,23–6,61). Pri CNN-LSTM je porovnanie
čisté (rovnaká konfigurácia). **H5 sa nepotvrdila** –
počasie zo staníc v okolí model nevyužije lepšie, než to, čo už vidí na samotných letiskách. Možné
dôvody: (i) 9 kanálov navyše na riedkej mriežke (86 zo 153 buniek má stanicu) zvyšuje šum viac ako
signál pri ≈ 5 800 oknách; (ii) počasie, ktoré k letisku dorazí, model v okne L = 24 h uvidí aj na
samotnom letisku, takže E2 prináša najmä informáciu o počasí, ktoré letisko nezasiahne; (iii) rovnaký výsledok pri dvoch rôznych architektúrach naznačuje,
že ide o vlastnosť dát, nie modelu. Ide o obdobu výsledku A = I pri štandardnom TGCN (3.4): viac
priestorovej informácie bez vhodného spôsobu, ako ju oddeliť od vlastného signálu letiska, nepomôže.

**Čas tréningu** (orientačne, rôzny hardvér): TGCNSkip `flights` ≈ 10 min/beh na CPU (medián 15 finálnych behov, 8 jadier, 19 epoch),
ConvLSTM ≈ 8 min/beh na GPU T4 (12 epoch; na našom CPU trvala jedna dávka desiatky sekúnd, teda
rádovo hodiny na beh), CNN-LSTM ≈ 4–5 min/beh na notebookovom GPU RTX 4050 (D, `cnnlstm_runs.csv`).
Časy z ladenia (paralelné behy) sa nepoužívajú.

## 3.12 Graf vs. mriežka: výhody a obmedzenia

*Tabuľka 3.21: Graf vs. mriežka: porovnanie TGCN a ConvLSTM.*

| | TGCN / TGCNSkip (graf) | ConvLSTM (mriežka) |
|---|---|---|
| priestor | zadaný maticou → vieme testovať *ktorý* mechanizmus (lety vs. vzdialenosť, H2) | daný geografickou blízkosťou, susedstvo = jadro k × k |
| informácia | iba 6 letísk | celá mapa: E2 aj počasie mimo letísk |
| spojenie priestoru a času | GCN na vstupe v bránach GRU | konvolúcia na vstupe aj na skrytom stave |
| parametre | 10–13 tis. | 220–380 tis. |
| výpočet | minúty na CPU | GPU nutné (24 krokov × 2 vrstvy × 4 brány konvolúcie cez mapu) |
| stabilita | sm. odch. cez seedy ≤ 0,08 min | do 0,41 min, preučenie po 3–4 epochách |
| výsledok (foldy, h = 1 / 3 / 6) | **5,67 / 6,50 / 6,92** | 6,16 / 6,80 / 7,22 |

**Prečo graf vyhral.** Úloha má iba 6 cieľových bodov. Mriežka 17 × 9 = 153 buniek ich obsahuje 6
a zvyšok sú nuly (E1) alebo riedke počasie (E2), takže ConvLSTM musí veľkú časť kapacity minúť na mapu,
z ktorej sa predikuje iba v 6 bunkách. Graf pracuje priamo s letiskami a ich vzťahmi (lety), čo je
pri 5 800 tréningových oknách efektívnejšie. Rozhodujúca bola však aj úprava TGCNSkip: štandardný TGCN
bol horší ako ConvLSTM aj CNN-LSTM pri h = 1 (6,61 vs. 6,35 / 6,43 min, hlavný test, priemer predikcií). Spoločný záver
pre obe reprezentácie: **priestorová informácia pomáha iba vtedy, keď ju model vie oddeliť od vlastného
signálu letiska** (skip cesta pri grafe; pri mriežke sa to s E2 nepodarilo).

**Kedy by mriežka mala zmysel.** Pri predikcii pre mnoho letísk naraz alebo pre celú oblasť (napr.
regionálne obmedzenia letovej prevádzky) a pri dlhších horizontoch, kde by sa front pohyboval po mape
dlhšie, ako ho okno L vidí na letiskách. Pre 6 letísk a horizont do 6 h je graf vhodnejší.

**Poznámka k testom.** Diebold–Mariano na foldoch spája časové rady cez hranice štvrťrokov Q1–Q4;
pri oneskorení ≤ 6 h ide o zanedbateľný počet párov.

---

### Reprodukcia

Prostredie: Python 3.11, `requirements.txt` (README, časť „Prostredie“). Z koreňa repozitára:

```bash
# TGCN – všetky matice, hlavné rozdelenie, 3 seedy (štandardný aj skip variant, ~25 min / variant)
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44
python -m src.models.tgcn.train --adj all --split main --seeds 42 43 44 --skip
# foldy Q1–Q4 (hodnotenie po počasí)
python -m src.models.tgcn.train --skip --adj flights  --split all --seeds 42 43 44
python -m src.models.tgcn.train --skip --adj identity --split all --seeds 42 43 44
# ladenie TGCNSkip flights (12 konfigurácií, ~1 h pri 4 procesoch) -> results/tables/C/tgcn_tuning.csv
python -m src.models.tgcn.tune --workers 4

# ConvLSTM (GPU; notebook notebooks/03_convlstm_gpu.ipynb robí to isté na Kaggli)
python -m src.grid.build_grid                       # X_grid*.npy (nie sú v gite), ~5 s
python -m src.models.convlstm.tune                  # 12 konfigurácií × E1, E2 -> convlstm_tuning.csv
python -m src.models.convlstm.train --tuned --split main Q1 Q2 Q3 Q4   # 30 behov

# tabuľky kapitoly -> results/tables/C/
python -m src.eval.run_c                  # hlavné rozdelenie
python -m src.eval.run_c --split folds    # Q1–Q4 spolu
python -m src.eval.figures_c              # obrázky C1–C6 -> results/figures/C/ (po run_c)
```

Behy majú pevný seed; na CPU sú výsledky reprodukovateľné na ±0,01 min (poradie operácií v
paralelných vláknach). Každý beh zapíše `results/logs/C/<model>_<matica>_<split>_s<seed>.json`
(hyperparametre, priebeh validačnej MAE, najlepšia epocha, čas, počet parametrov).
