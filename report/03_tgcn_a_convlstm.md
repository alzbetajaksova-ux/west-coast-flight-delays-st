# 3 Formulácia problému, TGCN a ConvLSTM

*Autor kapitoly: osoba C. Kód: `src/eval/`, `src/models/tgcn/`, `src/models/convlstm/`. Všetky čísla sú
reprodukovateľné príkazmi na konci kapitoly; tabuľky sú v `results/tables/C/`, obrázky
v `results/figures/C/`, predikcie v `results/preds_<model>_<matica>_<split>_s<seed>.npz`, priebeh tréningu
v `results/logs/C/`.*

> **Stav kapitoly (pracovná verzia, 30. 11. 2026):** hotové 3.1–3.9 (formulácia, hodnotenie, TGCN na
> hlavnom rozdelení aj na foldoch, 48 tréningových behov). ConvLSTM (3.10–3.11) čaká na `X_grid.npy` od D. Hyperparametre
> TGCN sú zatiaľ predvolené, ladenie s rovnakým rozpočtom ako D je otvorené (3.12).

Kapitoly 1 a 2 opísali dáta, ich časovú a priestorovú štruktúru a sformulovali hypotézy H1–H8.
Táto kapitola **definuje predikčnú úlohu, spoločný spôsob hodnotenia všetkých modelov a prvé dva
modely – TGCN (graf letísk) a ConvLSTM (mriežka)** – a overuje, ktoré hypotézy z analýzy platia.
Každé zistenie má číslo, 95 % interval a odkaz na tabuľku.

### Mapa kapitoly: sekcia → tabuľky, obrázky, kód

Tabuľky sú v `results/tables/C/`, obrázky v `results/figures/C/`. Prefix tabuľky `C_main_` = hlavný test
(nov–dec), `C_folds_` = 4 štvrťročné foldy spolu; `tgcn` = štandardný TGCN, `tgcnskip` = variant 3.5.

| Sekcia | Obsah | Tabuľky | Obrázky | Kód |
|---|---|---|---|---|
| 3.1 | formulácia problému | – (čísla z kap. 1 a 2) | – | – |
| 3.2 | spoločné hodnotenie | – | – | `src/eval/compare.py` |
| 3.3 | TGCN: architektúra, tréning | – | – | `src/models/tgcn/model.py`, `train.py` |
| 3.4 | TGCN vs. baseline, stabilita seedov | `C_main_by_horizon`, `C_main_seeds`, `C_main_vs_baseline` | C1, C6 | `src/eval/run_c.py` |
| 3.5 | oversmoothing, TGCNSkip | `C_main_skip_vs_tgcn`, `C_main_graf_vs_identity` | C2 | `TGCNSkip` v `model.py` |
| 3.6 | hypotézy H2–H4, H7, H8 | `C_main_<tgcn\|tgcnskip>_H2_matice`, `…_H3_ablacia`, `…_H4_SFO_dazd` | C2b | `run_c.py` |
| 3.7 | po počasí a letiskách, príklad SFO | `C_main_by_weather`, `C_main_by_airport` | C4, C5 | – |
| 3.8 | foldy, sneh | `C_folds_by_horizon`, `C_folds_by_weather`, `C_folds_by_airport`, `C_folds_seeds`, `C_folds_vs_baseline`, `C_folds_tgcnskip_H3_ablacia`, `C_folds_tgcnskip_H4_SFO_dazd` | C1 vpravo, C3 | – |
| 3.9 | výhody a obmedzenia TGCN | – | – | – |
| 3.10–3.11 | ConvLSTM, porovnanie s TGCN | *(doplní sa)* | *(doplní sa)* | `src/models/convlstm/` |
| 3.12 | otvorené body, závislosti | – | – | – |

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

*Pre modely:* všetky modely dostanú rovnaké okná (`WindowDataset`), rovnaké rozdelenia, rovnakú
normalizáciu (μ, σ iba z tréningu) a ukladajú predikcie v rovnakom formáte. Porovnávajú sa výhradne
zo súborov `preds_*.npz`, nie z kódu modelov.

## 3.2 Spoločné hodnotenie modelov

(`src/eval/compare.py`, `src/eval/run_c.py`; nadväzuje na `src/baselines/evaluate.py` od A)

Hodnotiaci modul je spoločný pre C aj D. Okrem metrík od A (MAE, RMSE, n, bootstrap CI) pridáva to,
čo treba na **porovnanie dvoch modelov**:

| Funkcia | Čo robí |
|---|---|
| `align(...)` | zarovná predikcie na spoločné t0 a overí, že y_true a maska sú rovnaké |
| `average_seeds(...)` | priemer predikcií z 3 behov (seedov) toho istého modelu |
| `paired_bootstrap(...)` | ΔMAE = A − B s 95 % CI; párový blokový bootstrap po dňoch (oba modely na rovnakých dňoch); funguje aj na nesúvislých podmnožinách (kategória, letisko) |
| `diebold_mariano(...)` | DM test rovnakej presnosti na rade d<sub>t</sub> = priemer cez platné letiská \|e<sub>A</sub>\| − \|e<sub>B</sub>\|; Newey–West rozptyl s oneskorením max(h − 1, ⌊T<sup>1/3</sup>⌋), korekcia Harvey–Leybourne–Newbold, t-rozdelenie |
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

(`src/models/tgcn/model.py`, PyTorch Geometric Temporal 0.56, trieda `TGCN`; Zhao et al., 2019)

TGCN spája **grafovú konvolúciu** (priestor, prednáška 04 – matica váh W) s **GRU** (čas, prednáška 07).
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

| Časť | Voľba | Prečo |
|---|---|---|
| vstup | 22 príznakov uzla + naučiteľné vnorenie letiska (4 čísla) | zdieľané váhy + rôzna citlivosť letísk na počasie (2.2) |
| rekurencia | 1 × TGCN, 32 skrytých jednotiek, 24 krokov | malý model pre 6 uzlov a ~5 800 tréningových okien |
| výstup | MLP na každom uzle z H<sub>24</sub> → 3 horizonty | priama viachorizontová predikcia |
| strata | maskovaná L1 (MAE) na normalizovanom *y* | metrika je MAE; cieľ je šikmý (1.3), L1 je odolná voči chvostom |
| tréning | Adam (lr 10⁻³, weight decay 10⁻⁴), dávka 64, orezanie gradientu 1,0, ReduceLROnPlateau, skoré zastavenie (trpezlivosť 8) podľa validačnej MAE | rovnaké pre všetky varianty |
| dávky | B okien = jeden nesúvislý graf s 6B uzlami | štandardný postup v PyG |

Model má **10 139 parametrov** (pre porovnanie: VARX má 3 168 × 18 = 57 024 koeficientov). Tréning
na CPU trvá 5–10 min (najlepšia epocha 5–21, `results/logs/C/`).

**Matice susednosti** (od B, 2.1): `chain` (reťazec zo zadania, 5 hrán), `dist` (Gaussovo jadro, σ =
501 km; rozpadne sa na {SEA, PDX} a {SFO, SJC, LAX, SAN}), `flights` (počet letov, takmer úplný graf,
SFO–SJC bez hrany) a **ablácia A = I** (prázdny graf, GCN pridá iba slučky → každé letisko vidí len
seba; model je 6 nezávislých GRU so zdieľanými váhami). Každý variant: 3 seedy (42, 43, 44).

## 3.4 TGCN na hlavnom teste

(`C1_mae_podla_horizontu.png`, `C6_priebeh_treningu.png`, `C_main_by_horizon.csv`, `C_main_seeds.csv`,
`C_main_vs_baseline.csv`)

**MAE (min), priemer ± sm. odchýlka cez 3 seedy:**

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
  medzi variantmi. Tréning konverguje za 5–12 epoch (C6); štandardný TGCN `flights` sa zastaví na
  validačnej MAE ≈ 6,2 min, A = I aj TGCNSkip klesnú pod 6,0 – rozdiel je viditeľný už pri tréningu,
  nie až na teste.
* **Štandardný TGCN je s každým grafom horší ako bez grafu.** Oproti A = I: `flights` +0,59 min
  (CI 0,41; 0,82), `dist` +0,46, `chain` +0,64 pri h = 1, všetko p < 0,001 (`C_main_tgcn_H3_ablacia.csv`).
  Priestorová informácia v tejto architektúre **škodí** – vysvetlenie je v 3.5.

## 3.5 Oversmoothing a variant TGCNSkip

(`C2_oversmoothing.png`, `src/models/tgcn/model.py` – trieda `TGCNSkip`; `C_main_skip_vs_tgcn.csv`,
`C_main_graf_vs_identity.csv`)

**Príčina.** Vstup ide do brán TGCN *iba* cez grafovú konvolúciu. Pri normalizácii
D̂<sup>−1/2</sup>(A + I)D̂<sup>−1/2</sup> dostane vlastný uzol iba časť váhy (C2a): pri `flights`
**0,28 v SFO a 0,29 v LAX** (najviac susedov s veľkou váhou), najviac 0,46 v SJC; pri `dist` 0,39–0,54,
pri `chain` 0,33–0,50. Vlastné minulé meškanie a vlastné počasie letiska sa zmiešajú so susedmi
a model ich už nevie oddeliť (**oversmoothing**). Najviac to vadí práve tam, kde je
účinok lokálny (2.2): pri silnom daždi je TGCN `flights` horší ako A = I o +2,7 min (CI 1,0; 4,4),
pri hmle o +1,1 min (h = 1). Graf `dist`, ktorý vlastnému uzlu necháva najviac váhy, škodí najmenej
(C2b) – v súlade s vysvetlením.

**Úprava (naša, nie súčasť štandardného TGCN).** V `TGCNSkip` dostanú brány navyše vlastné príznaky
uzla bez konvolúcie: [GCN(X<sub>t</sub>, A) ‖ X<sub>t</sub> ‖ H<sub>t−1</sub>]. Rovnice GRU sú inak
rovnaké; parametrov je 12 635. Model tak oddelí „čo sa deje u mňa“ od „čo sa deje u susedov“.

**TGCNSkip, MAE (min), priemer ± sm. odchýlka cez 3 seedy:**

| Matica | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| `flights` | **5,92 ± 0,06** | **6,82 ± 0,04** | 7,47 ± 0,07 |
| `dist` | 5,99 ± 0,04 | 6,85 ± 0,03 | 7,46 ± 0,06 |
| `chain` | 6,00 ± 0,06 | 6,86 ± 0,07 | **7,45 ± 0,07** |
| A = I | 6,07 ± 0,04 | 6,94 ± 0,05 | 7,52 ± 0,08 |

**Skip vs. štandardný TGCN pri rovnakej matici (ΔMAE, ensemble 3 seedov):**

| Matica | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| `flights` | **−0,72** (−0,95; −0,53) | −0,32 (−0,48; −0,19) | −0,16 (−0,25; −0,08) |
| `dist` | −0,52 (−0,65; −0,41) | −0,15 (−0,22; −0,08) | −0,10 (−0,16; −0,03) |
| `chain` | −0,69 (−0,85; −0,55) | −0,24 (−0,34; −0,15) | −0,13 (−0,23; −0,02) |
| A = I | +0,00 (−0,03; 0,03) | +0,02 (−0,02; 0,05) | +0,02 (−0,03; 0,06) |

* Skip zlepší **každý graf** pri každom horizonte (p<sub>DM</sub> ≤ 0,008), najviac hustý `flights` (C2c).
  Po úprave sa znamienko prínosu grafu otočí: zo škody +0,46 až +0,64 min na zisk −0,06 až −0,13 min
  pri h = 1 (C2b).
* **Pri A = I skip nemení nič** (p > 0,39). Zlepšenie teda nepochádza z väčšieho počtu parametrov,
  ale z toho, že sa vlastný signál letiska už nerozrieďuje – vysvetlenie cez oversmoothing platí.
* TGCNSkip `flights` je najlepší model kapitoly: oproti VARX **−0,87 min pri h = 1** (CI −1,06; −0,68),
  −0,73 pri h = 3, −0,86 pri h = 6 (všetko p<sub>DM</sub> < 10⁻⁴).

*Pre modely:* pri malom a hustom grafe treba v GNN zachovať vlastnú cestu uzla (skip/residual).
Rovnaký problém môže mať ConvLSTM: konvolúcia 5 × 5 tiež mieša bunku letiska s okolím, ale
konvolučné jadro má pre stredovú bunku vlastnú váhu, takže by ho mal mať v menšej miere.

## 3.6 Overenie hypotéz z analýzy (hlavný test)

(`C_main_tgcnskip_H2_matice.csv`, `C_main_tgcnskip_H3_ablacia.csv`, `C_main_tgcnskip_H4_SFO_dazd.csv`;
TGCNSkip, ensemble 3 seedov)

| # | Hypotéza (2.11) | Výsledok | Verdikt |
|---|---|---|---|
| H2 | `flights` ≥ `dist`, `chain` | h = 1: `flights` lepší o −0,07 min oproti `dist` (CI −0,11; −0,02) aj `chain` (−0,07; p<sub>DM</sub> ≈ 0,02). h = 3, 6: matice nerozlíšiteľné | **platí, ale iba pri h = 1** |
| H3 | graf vs. A = I: malý celkový rozdiel, prínos hlavne pri počasí | celkovo graf pomáha pri h = 1 (−0,13; CI −0,19; −0,08) a h = 3 (−0,11), pri h = 6 nie (p = 0,45). Prínos je **za Jasna** (−0,21 min, p < 0,001) a pri hmle h = 1 (−0,21); pri daždi nevýznamný | **malý rozdiel platí; „hlavne pri počasí“ neplatí** |
| H4 | priestor pomôže LAX, SAN pri daždi v SFO, h = 3–6 | ΔMAE −0,24 až +0,31 min, všetky CI obsahujú 0 (74–89 hodín) | **nepotvrdená** |
| H7 | malé zlepšenie oproti VARX | −0,73 až −0,87 min (≈ 10–13 %) | **platí** |
| H8 | o snehu sa nedá rozhodnúť | pozri 3.8: sneh iba v teste Q1, v tréningu 0 hodín | **platí** |

Výsledok H3 zapadá do zistenia 4 z kapitoly 2: meškania letísk sa hýbu spolu hlavne cez **spoločný
šok** celej siete (36 % rozptylu anomálií). Graf letov prenáša práve tento celosieťový stav – preto
pomáha za Jasna a na krátky horizont – ale lokálny účinok počasia (dážď v SFO) je vlastnosťou uzla
a model ho berie z vlastných príznakov letiska, nie od susedov.

## 3.7 Výsledky po počasí a letiskách (hlavný test)

(`C4_mae_podla_letisk.png`, `C5_priklad_sfo.png`, `C_main_by_weather.csv`, `C_main_by_airport.csv`;
ensemble 3 seedov)

**MAE (min) podľa počasia v cieľovej hodine:**

| Kategória (n, h = 1) | h | VARX | TGCN `flights` | TGCN A = I | TGCNSkip `flights` |
|---|---|---|---|---|---|
| Jasno (5 331) | 1 | 6,45 | 6,11 | 5,70 | **5,55** |
| | 6 | 7,86 | 7,02 | 6,97 | **6,88** |
| Dážď slabý (605) | 1 | 7,90 | 8,00 | **6,80** | 6,94 |
| | 6 | 9,92 | 9,22 | **8,86** | 9,05 |
| Dážď stredný/silný (113) | 1 | 9,86 | 11,91 | 9,26 | **9,08** |
| | 6 | **14,15** | 15,01 | 14,63 | 14,48 |
| Hmla (546) | 1 | 7,88 | 8,84 | 7,56 | **7,35** |
| | 6 | 9,67 | 9,58 | **9,12** | 9,28 |

* **H1 (časť):** chyba rastie s intenzitou počasia u všetkých modelov – Jasno 5,6, slabý dážď 6,9,
  hmla 7,4, silný dážď 9,1 min (TGCNSkip, h = 1). Silný dážď je najťažší a pri h = 6 ho nijaký model
  nepredpovie lepšie ako VARX (113 hodín, intervaly široké).
* Zlepšenie neurónových modelov oproti VARX je **najväčšie za Jasna** (−0,9 až −1,0 min); pri počasí
  menšie a pri h = 6 pri silnom daždi žiadne.

**MAE (min) podľa letiska:**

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
  stupeň v grafe letov, takže oversmoothing ho zasiahne najviac (vlastná váha 0,28, C2a). TGCNSkip to
  odstráni (6,38; C4).

**Príklad: dážď v SFO 21. 11. 2018** (C5, h = 1). Počas dažďa vyskočí meškanie z ≈ 5 na 60–110 min.
Všetky modely nárast zachytia s oneskorením ≈ 1–2 h (počasie aj meškanie vidia až po tom, čo nastali)
a **podhodnotia vrchol**: TGCNSkip ≈ 65 min, VARX ≈ 60 min, štandardný TGCN `flights` iba ≈ 46 min –
jeho predikcia SFO je „pritiahnutá“ k susedom, kde nepršalo. Takto vyzerá oversmoothing na
jednotlivej udalosti. Mimo dažďa sú všetky modely blízko skutočnosti.

## 3.8 Foldy a hodnotenie po počasí vrátane snehu

(`C1_mae_podla_horizontu.png` vpravo, `C3_mae_podla_pocasia.png`, `C_folds_*.csv`; TGCNSkip `flights`
a A = I, každý fold 3 seedy, testy 4 štvrťrokov spojené –
40 405 platných letisko-hodín na horizont; v každom folde tréning obsahuje aj neskoršie mesiace, 1.7)

**Celkovo, MAE (min):**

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
* **H4 sa nepotvrdila ani tu:** LAX pri daždi v SFO graf nepomôže (+0,24; p = 0,07), SAN mierne
  pomôže iba pri h = 1 (−0,22; CI −0,45; 0,01) – hranične, 243 hodín.

**Podľa počasia, MAE (min) s 95 % CI (ensemble 3 seedov) a rozdiel TGCNSkip `flights` − VARX:**

| Kategória (n) | h | VARX | TGCNSkip `flights` | ΔMAE (CI) |
|---|---|---|---|---|
| Jasno (35 752) | 1 | 6,47 (6,3–6,6) | **5,57** (5,4–5,7) | −0,90 (−0,95; −0,85) |
| | 6 | 7,47 (7,3–7,7) | **6,74** (6,5–7,0) | −0,74 (−0,84; −0,65) |
| Dážď slabý (2 634) | 1 | 7,24 (6,8–7,7) | **6,18** (5,8–6,6) | −1,06 (−1,32; −0,83) |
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

## 3.10 ConvLSTM

*(čaká na `X_grid.npy` od D – mriežka 17 × 9, varianty E1 a E2; Keras `ConvLSTM2D`, strata iba
v 6 bunkách letísk, receptívne pole SFO–LAX ≈ 4 bunky → jadro 5 × 5 alebo 3 vrstvy)*

## 3.11 Porovnanie TGCN a ConvLSTM

*(doplní sa: výsledky po počasí a horizontoch, graf vs. mriežka, kde sa spája priestor a čas,
počet parametrov, čas tréningu; E1 vs. E2 ako obdoba ablácie A = I)*

## 3.12 Otvorené body

* **Ladenie hyperparametrov** s rovnakým rozpočtom ako D (napr. 12 konfigurácií na validácii) –
  zatiaľ všetky varianty TGCN bežia s rovnakými predvolenými hodnotami (3.3), takže ich vzájomné
  porovnanie je férové, porovnanie s ConvLSTM/CNN-LSTM bude férové až po spoločnom ladení.
* ConvLSTM E1 a E2 na hlavnom rozdelení aj foldoch (3 seedy).
* Do záverečnej kapitoly (B + D): H1 a H5, H6 po dodaní ConvLSTM a CNN-LSTM.

**Závislosti na ostatných (stav 30. 11.):**

| Od | Čo potrebujeme | Na čo |
|---|---|---|
| D | `X_grid.npy` (E1, E2) + `scaler_grid.json`, popis kanálov | ConvLSTM (3.10) |
| D | dohoda o ladení: 12 konfigurácií, 3 seedy, výber na validácii | férové porovnanie modelov |
| D | názvy predikcií `preds_cnnlstm_<variant>_<split>_s<seed>.npz` | `run_c` / `compare.py` ich načíta automaticky |
| B | kontrola 3.6 – či sme H2–H4 overili tak, ako boli myslené | záverečná kapitola |

| Kto | Čo od nás potrebuje | Stav |
|---|---|---|
| D | `src/eval/` (porovnanie, DM, bootstrap) a formát/názvy súborov | hotové |
| D | `preds_tgcn*`, `preds_convlstm*` na hlavnom rozdelení aj foldoch | TGCN hotové, ConvLSTM po `X_grid` |
| B + D | výsledky k hypotézam H1–H8 | 3.6–3.8 hotové |
| všetci | kapitola Formulácia problému (3.1) | hotové, na kontrolu |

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

# tabuľky kapitoly -> results/tables/C/
python -m src.eval.run_c                  # hlavné rozdelenie
python -m src.eval.run_c --split folds    # Q1–Q4 spolu
python -m src.eval.figures_c              # obrázky C1–C6 -> results/figures/C/ (po run_c)
```

Behy majú pevný seed; na CPU sú výsledky reprodukovateľné na ±0,01 min (poradie operácií v
paralelných vláknach). Každý beh zapíše `results/logs/C/<model>_<matica>_<split>_s<seed>.json`
(hyperparametre, priebeh validačnej MAE, najlepšia epocha, čas, počet parametrov).
