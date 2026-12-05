# 4 CNN-LSTM a porovnanie všetkých modelov

*Autor kapitoly: osoba D. Kód: `src/grid/`, `src/models/cnn_lstm/`. Tabuľky sú v `results/tables/D/`,
obrázky v `results/figures/D/`, predikcie v `results/preds_cnnlstm_<E1|E2>_<split>_s<seed>.npz`. Čísla počíta spoločný hodnotiaci
modul `src/eval/` (3.2), takže sedia s tabuľkami kapitoly 3; príkazy sú na konci kapitoly.*

Kapitola 3 zaviedla úlohu, hodnotenie a dva modely, ktoré spájajú priestor a čas v jednej bunke:
TGCN (graf letísk) a ConvLSTM (mriežka). Táto kapitola opisuje **tretí model, CNN-LSTM, ktorý priestor
a čas spracuje postupne – najskôr priestor, potom čas** – a potom **porovná všetky tri modely** na
rovnakých dátach, oknách a rozdeleniach. Každé zistenie má číslo, 95 % interval a odkaz na tabuľku.

### Mapa kapitoly: sekcia → tabuľky, obrázky, kód

Prefix `main` = hlavný test (nov–dec 2018, 1 435 okien), `folds` = štyri štvrťročné testy spolu
(8 644 okien, jediné miesto so snehom). Ak nie je uvedené inak, metriky sú **z priemeru predikcií
3 seedov** (ensemble, ako v 3.11); MAE jednotlivých seedov slúži iba na stabilitu tréningu.

*Tabuľka 4.1: Mapa kapitoly: sekcie, tabuľky, obrázky a kód.*

| Sekcia | Obsah | Tabuľky (`results/tables/D/`) | Obrázky | Kód |
|---|---|---|---|---|
| 4.1 | mriežka E1/E2, architektúra | – | – | `src/grid/build_grid.py`, `src/models/cnn_lstm/model.py` |
| 4.2 | tréning, ladenie, hĺbka kódera | `cnnlstm_tuning`, `cnnlstm_runs` | – | `train.py`, `tune.py` |
| 4.3 | CNN-LSTM vs. baseline, stabilita | `D_porovnanie`, `D_rozdiely` | – | `compare.py` |
| 4.4 | porovnanie troch modelov (H6, H7) | `D_porovnanie`, `D_rozdiely`, `D_modely` | obr. 4.1 | `compare.py` |
| 4.5 | po počasí a letiskách (H1, H8) | `D_porovnanie_pocasie`, `D_porovnanie_letiska`, `D_letisko_pocasie` | obr. 4.2 | `compare.py` |
| 4.6 | E1 vs. E2 – počasie z okolia (H5) | `D_rozdiely`, `D_rozdiely_letiska` | – | `compare.py` |
| 4.7 | podhodnocovanie meškania | `cnnlstm_bias` | – | `bias.py` |
| 4.8 | prečo sa modely líšia | – | – | – |
| 4.9 | výhody a obmedzenia CNN-LSTM | – | – | – |
| 4.10 | hypotézy H1–H8 pre všetky tri modely | – | – | – |

Stĺpce: `n` = počet platných letisko-hodín, `MAE_lo/hi` = 95 % interval (blokový bootstrap po dňoch),
`dMAE` = MAE(A) − MAE(B) (záporné = A je lepší), `p_dm` = Diebold–Mariano.

---

## 4.1 Mriežka a architektúra „najskôr priestor, potom čas“

**Mriežka** (`build_grid.py`) pokrýva západné pobrežie 32–49° s. š. × 125–116° z. d. v bunkách 1° × 1°,
teda 17 riadkov × 9 stĺpcov = 153 buniek (riadok 0 = sever). Každé letisko padne do inej bunky.
Stavia sa v dvoch variantoch:

*Tabuľka 4.2: Varianty mriežky E1 a E2.*

| Variant | Kanály | Obsah |
|---|---|---|
| **E1** | 23 | 22 príznakov z `X_nodes` v bunkách 6 letísk + maska letiska; časové príznaky na celej mape |
| **E2** | 32 | E1 + 8 kanálov počasia zo **227 staníc** regiónu agregovaných po bunkách (86 buniek) + maska stanice |

E1 nesie presne tú istú informáciu ako vstup TGCN – rozdiel medzi grafom a mriežkou je tak iba
v reprezentácii, nie v dátach. E2 ⊃ E1, takže rozdiel E2 − E1 meria prínos počasia mimo letísk (H5).
Hodnoty sa škálujú bez centrovania (σ = RMS z tréningu), aby prázdne bunky ostali presne 0. Zrážky
staníc sú orezané na 1 palec/h (vyššie hodnoty sú chyby merania, napr. stanica KGRF až 13,5;
199 z 262 090 záznamov). Zadanie uvádza 222 staníc; v dátach od osoby A ich je 227.

**CNN-LSTM** (`model.py`, Keras 3 [4]; spojenie CNN a LSTM podľa Donahue a kol. [8]) spracuje okno L = 24 hodín v dvoch oddelených krokoch:

1. **Priestor:** na každú hodinovú mapu [17 × 9 × kanály] sa zvlášť (rovnakými váhami,
   `TimeDistributed`) aplikujú bloky Conv2D 3 × 3 + MaxPooling 2 × 2. Po dvoch blokoch má mapa
   4 × 2 bunky × 64 filtrov; tie sa **sploštia** a Dense vrstva z nich spraví vektor hodiny (64 čísel).
2. **Čas:** LSTM (64 jednotiek) prečíta sekvenciu 24 vektorov a z posledného stavu Dense vrstva
   predpovie 3 horizonty × 6 letísk naraz.

Strata je Huberova s maskou (iba platné letisko-hodiny), cieľ je normalizovaný. Model má 92 178
parametrov (E1) a 94 770 (E2).

Podstatné pre porovnanie s ostatnými modelmi je **sploštenie a pooling**. Dva poolingy 2 × 2 po sebe
zlúčia bloky 4 × 4 buniek: SFO a SJC (riadok 11, stĺpce 2 a 3) skončia v jednej bunke. Po sploštení
model nevie, ktorý údaj patril ktorej bunke, inak než cez naučené váhy Dense vrstvy, a časová
dynamika (LSTM) pracuje už iba so súhrnom celej mapy. ConvLSTM naopak drží stav ako mapu a TGCN
pracuje priamo so 6 uzlami (4.8).

*Okrajový efekt:* pooling 2 × 2 na 17 riadkoch zahodí posledný riadok (16), v ktorom leží **SAN**.
Informácia zo SAN sa do modelu dostane iba cez konvolúciu 3 × 3 v susednom riadku 15. CNN-LSTM má
v SAN chybu ako ConvLSTM (foldy h = 1: 6,63 vs. 6,40 min, rozdiel podobný ako na ostatných
letiskách), takže to model zrejme kompenzuje, ale do budúcnosti by bolo čistejšie mapu doplniť na
párny počet riadkov (`padding="same"` aj v poolingu).

## 4.2 Tréning, ladenie a hĺbka kódera

Tréning: Adam (lr 10⁻³, orezanie gradientu 1,0), dávka 64, najviac 60 epoch, skoré zastavenie podľa
validačnej MAE (trpezlivosť 8) s návratom k najlepším váham a ReduceLROnPlateau. Test sa pri tréningu
ani výbere nepoužíva.

**Ladenie** (`tune.py`, `cnnlstm_tuning.csv`): rovnaký rozpočet ako pri TGCNSkip a ConvLSTM –
12 konfigurácií (predvolená + 11 náhodných zo siete hĺbka {1, 2, 3} × filtre {16, 32} × veľkosť vektora
a LSTM {32, 64, 128} × dropout {0,2; 0,4} × lr {10⁻³; 3·10⁻⁴}), 1 seed, hlavné rozdelenie, výber podľa
validačnej MAE. L = 24 sa neladí, lebo iné L by zmenilo testovacie okná všetkých modelov.

*Tabuľka 4.3: Ladenie CNN-LSTM: validačná MAE (min) podľa poradia konfigurácie.*

| Poradie | E1 | val. MAE | E2 | val. MAE |
|---|---|---|---|---|
| 1 | **predvolená** (hĺbka 2, 32 filtrov, 64, dropout 0,2, lr 10⁻³) | **6,141** | **predvolená** | **6,309** |
| 2 | hĺbka 3, vektor 128 | 6,157 | dropout 0,4 | 6,317 |
| 3 | dropout 0,4 | 6,186 | hĺbka 3, vektor 128 | 6,333 |
| 12 | hĺbka 3, 16 filtrov, vektor 32 | 6,583 | hĺbka 1, 16 filtrov, lr 3·10⁻⁴ | 6,861 |

* Pre oba varianty vyhrala **predvolená konfigurácia**, takže E1 aj E2 majú rovnakú architektúru
  a ich porovnanie (4.6) je čisté – na rozdiel od ConvLSTM (3.10, pozn. ¹ v 3.11).
* Náskok pred druhou konfiguráciou je iba 0,016 (E1) a 0,008 min (E2), kým validačná MAE tej istej
  konfigurácie sa medzi seedmi líši o 0,2 (E1) až 0,3 min (E2). Prvé tri konfigurácie sú teda
  prakticky rovnocenné.
* **Hĺbka kódera** (experiment zo zadania): najlepšie konfigurácie s hĺbkou 1, 2 a 3 majú validačnú
  MAE 6,24 / 6,14 / 6,16 (E1). Rozdiely sú v rámci rozptylu seedov, takže hĺbka 1–3 výsledok
  nemení. Pri hĺbke 1 ostane po poolingu mapa 8 × 4, pri hĺbke 3 iba 2 × 1 bunka – ani jedno modelu
  výrazne nepomôže ani neuškodí.
* Nižší lr (3·10⁻⁴) skončil v strede až na konci poradia: pri rovnakej trpezlivosti skorého zastavenia
  sa model nestihne dostať na úroveň predvolenej konfigurácie.

Finálne behy: E1, E2 × hlavné rozdelenie + Q1–Q4 × seedy 42, 43, 44 = 30 behov (`cnnlstm_runs.csv`).
Medián je 15 epoch, najlepšia epocha 7 (E1), čas 4,4 min/beh na notebookovom GPU RTX 4050.

## 4.3 CNN-LSTM vs. baseline

(`D_porovnanie.csv`, `D_rozdiely.csv`)

*Tabuľka 4.4: CNN-LSTM a baseline modely – MAE (min).*

| Model | hlavný test MAE h = 1 / 3 / 6 | foldy Q1–Q4 MAE h = 1 / 3 / 6 |
|---|---|---|
| persistence | 8,29 / 9,40 / 10,51 | 8,42 / 9,40 / 10,41 |
| sezónny + AR(1) | 7,53 / 7,88 / 8,19 | 7,35 / 7,62 / 7,80 |
| lineárny VARX | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **CNN-LSTM E1** | **6,43 / 6,86 / 7,39** | **6,30 / 6,68 / 7,10** |
| CNN-LSTM E2 | 6,74 / 7,10 / 7,66 | 6,50 / 6,79 / 7,15 |

95 % intervaly CNN-LSTM E1: hlavný test (5,86–7,11) / (6,23–7,61) / (6,54–8,42), foldy (6,15–6,49) /
(6,51–6,87) / (6,87–7,34).

**CNN-LSTM E1 − VARX** (ΔMAE, 95 % CI; všetky p<sub>DM</sub> < 0,001):

*Tabuľka 4.5: CNN-LSTM E1 − VARX – ΔMAE (min, 95 % CI).*

| | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| hlavný test | −0,33 (−0,52; −0,13) | −0,66 (−0,89; −0,44) | −0,92 (−1,24; −0,60) |
| foldy | −0,28 (−0,33; −0,23) | −0,45 (−0,51; −0,39) | −0,54 (−0,63; −0,46) |

* CNN-LSTM E1 je lepší ako VARX pri každom horizonte na hlavnom teste aj na foldoch a **výhoda rastie
  s horizontom**. Možné vysvetlenie: VARX predlžuje lineárne posledné hodnoty, kým LSTM sa naučí denný
  profil a návrat k nemu.
* RMSE je pri h = 1 horšia ako VARX (hlavný test 10,83 vs. 10,15, foldy 9,54 vs. 9,51): model mieri
  na „typickú“ hodinu a podhodnocuje vrcholy (4.7).
* **Stabilita:** sm. odchýlka MAE jednotlivých seedov E1 je 0,10–0,14 min (hlavný test) a 0,03–0,04 min
  (foldy). Ensemble 3 seedov je o 0,07–0,10 min lepší ako priemerný seed.

## 4.4 Porovnanie troch modelov

(obr. 4.1, `D_porovnanie.csv`, `D_rozdiely.csv`, `D_modely.csv`; ConvLSTM a TGCNSkip podrobne v 3.4–3.11)

*Tabuľka 4.6: Porovnanie troch modelov a VARX: parametre, tréning a MAE (min).*

| Model | vstup | parametre | epochy (najlepšia) | čas/beh | hlavný test h = 1 / 3 / 6 | foldy h = 1 / 3 / 6 |
|---|---|---|---|---|---|---|
| lineárny VARX | 6 × 22 | 57 024 | – | – | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **TGCNSkip `flights`** | graf | **12 635** | 19 (11) | 10,1 min, CPU | **5,89 / 6,78** / 7,41 | **5,67 / 6,50 / 6,92** |
| ConvLSTM E1 | mriežka | 381 155 | 12 (4) | 8,0 min, GPU T4 | 6,35 / 7,05 / 7,51 | 6,16 / 6,80 / 7,22 |
| CNN-LSTM E1 | mriežka | 92 178 | 15 (7) | 4,4 min, GPU RTX 4050 | 6,43 / 6,86 / **7,39** | 6,30 / 6,68 / 7,10 |

Epochy a čas sú mediány z 15 finálnych behov (hlavné rozdelenie + 4 foldy × 3 seedy, z logov
a tabuliek behov). Časy sú z rôzneho hardvéru, teda iba orientačné.

![Obrázok 4.1](../results/figures/D/D1_mae_podla_horizontu.png)

*Obrázok 4.1: MAE troch modelov a VARX podľa horizontu: hlavný test (vľavo) a foldy Q1–Q4 (vpravo); priemer predikcií 3 seedov, 95 % CI.*

**Párové rozdiely ΔMAE (min, 95 % CI)** – CNN-LSTM E1 mínus ostatné modely:

*Tabuľka 4.7: CNN-LSTM E1 mínus ostatné modely – ΔMAE (min, 95 % CI).*

| A − B | hlavný test h = 1 / 3 / 6 | foldy h = 1 / 3 / 6 |
|---|---|---|
| CNN-LSTM − TGCNSkip | **+0,54** (0,42; 0,67) / +0,08 (−0,01; 0,16), p = 0,13 / −0,02 (−0,14; 0,09), p = 0,68 | **+0,63** (0,59; 0,68) / **+0,18** (0,15; 0,22) / **+0,18** (0,13; 0,23) |
| CNN-LSTM − ConvLSTM | +0,08 (0,00; 0,16), p = 0,06 / **−0,19** (−0,29; −0,09) / −0,12 (−0,25; 0,02), p = 0,10 | **+0,15** (0,11; 0,18) / **−0,12** (−0,16; −0,08) / **−0,12** (−0,19; −0,07) |

Tučne = p<sub>DM</sub> < 0,001; nevýznamné rozdiely majú uvedené p<sub>DM</sub>.

* **Všetky tri neurónové modely sú lepšie ako VARX** pri každom horizonte (p<sub>DM</sub> < 0,001),
  ale zlepšenie je iba **0,3–0,9 min, teda 4–14 % MAE VARX**. **H7 platí:** počasie vysvetľuje iba malú
  časť meškania (2.9) a väčšinu predpovede nesie denný profil a posledné hodnoty, ktoré zachytí aj
  lineárny model.
* **TGCNSkip je najlepší** na foldoch pri všetkých horizontoch a na hlavnom teste pri h = 1, so 7×
  menej parametrami ako CNN-LSTM a 30× menej ako ConvLSTM. Na hlavnom teste pri h = 3 a 6 je CNN-LSTM
  s ním **nerozlíšiteľný**.
* **CNN-LSTM vs. ConvLSTM:** ConvLSTM je lepší pri h = 1 (na foldoch o 0,15 min, na hlavnom teste
  nevýznamne), CNN-LSTM pri h = 3 a 6 (o 0,12–0,19 min, na hlavnom teste pri h = 6 nevýznamne).
  Možné vysvetlenie, ktoré sme netestovali: ConvLSTM drží detailný stav mapy, ktorý pomáha zachytiť, čo
  sa deje práve teraz, kým pri dlhšom horizonte rozhoduje skôr denný profil, ktorý jednoduchší CNN-LSTM
  so 4× menej parametrami a pomalším preučením (najlepšia epocha 7 vs. 4) odhadne stabilnejšie.
* **H6 platí čiastočne:** model so spojeným priestorom a časom na grafe (TGCNSkip) je aspoň taký dobrý
  ako CNN-LSTM všade a väčšinou lepší. ConvLSTM je však lepší iba pri h = 1; pri h = 3 a 6 je horší ako
  CNN-LSTM. Spojenie priestoru a času v bunke samo osebe nestačí – rozhoduje aj reprezentácia (graf
  6 uzlov vs. mriežka 153 buniek, 4.8).

## 4.5 Po počasí a letiskách

(obr. 4.2, `D_porovnanie_pocasie.csv`, `D_porovnanie_letiska.csv`, `D_letisko_pocasie.csv`; foldy, kde je aj sneh)

*Tabuľka 4.8: MAE (min) podľa počasia v cieľovej hodine, foldy, v zátvorke 95 % CI.*

| Kategória (n pri h = 1) | h | VARX | TGCNSkip | ConvLSTM E1 | CNN-LSTM E1 |
|---|---|---|---|---|---|
| Jasno (35 752) | 1 | 6,47 (6,3–6,6) | **5,57 (5,4–5,7)** | 6,04 (5,9–6,2) | 6,18 (6,0–6,3) |
| | 6 | 7,47 (7,3–7,7) | **6,74 (6,5–7,0)** | 7,05 (6,9–7,3) | 6,92 (6,7–7,1) |
| Dážď slabý (2 634) | 1 | 7,24 (6,8–7,7) | **6,17 (5,8–6,6)** | 6,83 (6,5–7,3) | 6,89 (6,5–7,3) |
| | 6 | 8,47 (7,8–9,1) | **7,74 (7,1–8,4)** | 7,98 (7,4–8,6) | 7,90 (7,3–8,6) |
| Dážď stredný/silný (301) | 1 | 9,02 (8,0–10,2) | **8,46 (7,4–9,7)** | 9,42 (8,1–10,9) | 9,54 (8,1–11,1) |
| | 6 | **12,11 (9,9–15,0)** | 12,42 (10,1–15,3) | 12,12 (9,7–15,2) | 12,51 (10,1–15,5) |
| Hmla (1 657) | 1 | 7,45 (6,4–8,7) | **6,44 (5,4–8,0)** | 6,99 (6,0–8,5) | 7,33 (6,2–8,7) |
| | 6 | 8,89 (7,5–10,8) | **8,41 (6,9–10,4)** | 8,51 (7,1–10,5) | 8,60 (7,1–10,5) |
| Sneh (61) | 1 | **8,85 (6,9–11,2)** | 9,20 (7,0–11,8) | 9,54 (7,6–11,7) | 10,49 (7,7–13,5) |
| | 6 | **9,88 (8,2–11,2)** | 10,98 (9,3–12,3) | 10,94 (9,5–12,0) | 10,84 (8,9–12,0) |

![Obrázok 4.2](../results/figures/D/D2_mae_podla_pocasia.png)

*Obrázok 4.2: MAE troch modelov a VARX podľa počasia v cieľovej hodine, foldy Q1–Q4, h = 1 a h = 6 (95 % CI).*

* **Výhoda CNN-LSTM pred VARX je najväčšia za Jasna a pri slabom daždi** (h = 6: −0,56 a −0,57 min,
  CI pod nulou). Pri **strednom/silnom daždi** je rozdiel nevýznamný pri každom horizonte
  (napr. h = 1: +0,52, CI −0,15; 1,18) – ≈ 300 hodín s vrcholmi 60–110 min nestačí, aby sa ich model
  naučil.
* **Sneh** (61 h, iba SEA a PDX vo Q1): CNN-LSTM je pri h = 1 a 3 horší ako VARX (+1,64, CI 0,70; 2,41
  a +1,45, CI 0,50; 2,27), pri h = 6 nevýznamne. Vyššiu MAE ako VARX majú pri snehu všetky tri
  neurónové modely – sneh je iba vo Q1, takže ho tréning tohto foldu takmer neobsahuje (3.8); ide
  o vlastnosť dát, nie architektúry. **H8 platí:** intervaly sú 3–6 min široké a záver o snehu sa
  urobiť nedá.
* **CNN-LSTM vs. ConvLSTM po počasí** (`D_rozdiely.csv`): ConvLSTM je lepší pri h = 1 za Jasna (+0,14)
  a v hmle (+0,34, CI 0,15; 0,53); CNN-LSTM pri h = 3 a 6 za Jasna (−0,12 a −0,14). Pri daždi sú
  rozdiely nevýznamné.

**CNN-LSTM E1 podľa letiska × počasia (H1)** – foldy, h = 1, MAE v min (95 % CI), za čiarkou počet hodín:

*Tabuľka 4.9: CNN-LSTM E1 podľa letiska a počasia, foldy, h = 1 – MAE (min, 95 % CI), za čiarkou počet hodín.*

| Letisko | Jasno | Dážď slabý | Dážď stredný/silný | Hmla |
|---|---|---|---|---|
| SEA | 5,25 (5,0–5,5) | 5,58 (5,2–6,0), 977 | 7,63 (6,3–9,3), 101 | **11,02 (5,7–19,9)**, 240 |
| PDX | 7,00 (6,8–7,3) | 6,99 (6,5–7,4), 927 | 7,14 (5,3–9,3), 57 | 6,90 (5,2–8,4), 120 |
| SFO | 5,92 (5,7–6,1) | **9,36 (7,7–11,4)**, 224 | **12,13 (9,2–15,7)**, 68 | 7,20 (6,2–8,4), 230 |
| SJC | 7,70 (7,4–8,0) | 8,62 (7,2–10,2), 230 | 12,14 (6,8–19,5), 23 | 7,54 (6,4–8,7), 365 |
| LAX | 5,00 (4,9–5,1) | **8,39 (6,0–11,1)**, 154 | **12,63 (7,5–20,4)**, 31 | 5,17 (4,8–5,7), 564 |
| SAN | 6,54 (6,3–6,7) | 6,91 (5,8–8,2), 122 | 9,44 (7,5–11,5), 21 | 9,80 (6,8–13,9), 138 |

* **H1 platí aj pre CNN-LSTM:** najväčšie chyby sú pri **daždi v SFO a LAX** (o 3–8 min viac ako za
  Jasna) a pri **hmle v SEA** (11,0 vs. 5,3 min, interval je však široký). Hmla v LAX (5,17 vs. 5,00)
  a SJC (7,54 vs. 7,70) a celé počasie v PDX (6,9–7,1 vs. 7,0) sú „ľahké“ – chyba ako za Jasna, presne
  ako predpovedala analýza (2.2, 2.9). Silný dážď mimo SFO a SEA má málo hodín (21–57) a široké
  intervaly.
* **Po letiskách** (foldy, `D_porovnanie_letiska.csv`) je TGCNSkip najlepší na všetkých 6 letiskách.
  CNN-LSTM je pri h = 3 a 6 lepší ako ConvLSTM na 5 zo 6 letísk (napr. SFO h = 6: 8,16 vs. 8,35 min),
  pri h = 1 je ConvLSTM lepší na 5 zo 6. Pri h = 1 je pre všetky tri modely najťažšie SJC (CNN-LSTM 7,74 min; pri h = 6 je
  pre CNN-LSTM a TGCNSkip stále SJC, pre ConvLSTM SFO 8,35 vs. SJC 8,33) a najľahšie LAX (CNN-LSTM 5,12 pri h = 1; veľa letov na hodinu → stabilný priemer).

## 4.6 E1 vs. E2 – prínos počasia mimo letísk (H5)

(`D_rozdiely.csv`, `D_rozdiely_letiska.csv`)

**CNN-LSTM E2 − E1** (ΔMAE, 95 % CI; architektúra je rovnaká, 4.2):

*Tabuľka 4.10: CNN-LSTM E2 − E1 – ΔMAE (min, 95 % CI).*

| | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| hlavný test | +0,31 (0,21; 0,41) | +0,25 (0,13; 0,38) | +0,27 (0,12; 0,45) |
| foldy | +0,20 (0,17; 0,23) | +0,11 (0,08; 0,15) | +0,05 (0,00; 0,11) |

* **E2 je pri CNN-LSTM horší alebo rovnaký pri každom horizonte**; najviac uškodí pri h = 1.
* Po počasí (foldy): najviac E2 uškodí pri **strednom/silnom daždi** (h = 1: +0,82, CI 0,34; 1,26)
  a pri **snehu** (h = 6: +1,03, CI 0,62; 1,43), teda práve tam, kde by počasie z okolia malo pomôcť.
  Jediné zlepšenie je v hmle pri h = 6 (−0,17, CI −0,33; 0,00), na hranici významnosti.
* **Po letiskách pri h = 6** (H5 predpovedá zlepšenie pre LAX a SAN): CNN-LSTM E2 je na foldoch horší
  v LAX (+0,12, CI 0,04; 0,21), v SAN nerozlíšiteľný (+0,04, CI −0,04; 0,12); na hlavnom teste je horší
  v oboch (+0,27 a +0,35).
* **ConvLSTM** má na foldoch pri h = 6 v LAX a SAN naopak **mierne zlepšenie** (−0,10, CI −0,18; −0,04
  a −0,10, CI −0,18; −0,02), ktoré sa však na hlavnom teste nepotvrdilo (+0,08 v oboch, n. s.). Ide
  o 2 výsledky z 36 porovnaní (6 letísk × 3 horizonty × 2 vyhodnotenia), takže nemožno vylúčiť náhodu,
  a E1 a E2 majú pri ConvLSTM navyše inú architektúru (pozn. ¹ v 3.11).

**H5 sa nepotvrdila.** Pri CNN-LSTM, kde je porovnanie čisté, E2 nepomáha nikde. Pravdepodobný dôvod
je v architektúre: 9 kanálov navyše na 86 bunkách sa po dvoch poolingoch a sploštení zmieša s kanálmi
letísk do jedného vektora hodiny. Model tak nemá ako oddeliť „front sa blíži k LAX“ od „prší niekde
v regióne“ a ďalšie vstupy pri ≈ 5 800 tréningových oknách pridajú viac šumu ako signálu. Pri ConvLSTM,
ktorý polohu zachová, je zlepšenie iba na foldoch a nemožno ho odlíšiť od náhody; či by počasie z okolia
pomohlo modelu, ktorý vie, kde sa nachádza, by si vyžadovalo porovnanie s rovnakou architektúrou E1 a E2.

## 4.7 Podhodnocovanie meškania

(`cnnlstm_bias.csv`, `bias.py`; test nepoužitý)

Na teste majú všetky tri neurónové modely záporný priemer chyby (CNN-LSTM E1: −3,0 / −3,5 / −3,9 min
pri h = 1 / 3 / 6), ale medián chyby iba −0,6 až −0,9 min a nadhodnotia 44–47 % hodín (3.7). Zostávalo
overiť, či za podhodnocovanie môže Huberova strata alebo príliš rýchle učenie. Pustili sme tri
behy CNN-LSTM E1 (seed 42, hlavné rozdelenie) a chybu merali na **validácii** (september–október):

*Tabuľka 4.11: Behy CNN-LSTM E1 so stratou Huber, MAE a s nižším lr – chyba na validácii.*

| Beh | strata | lr | najlepšia epocha | val. MAE | priemer chyby | medián chyby | nadhodnotené hodiny |
|---|---|---|---|---|---|---|---|
| predvolený | Huber | 10⁻³ | 4 | **6,143** | −1,50 | +0,70 | 54 % |
| strata MAE | L1 (ako TGCN) | 10⁻³ | 7 | 6,145 | −1,26 | +0,66 | 54 % |
| nižší lr | Huber | 3·10⁻⁴ | 11 | 6,304 | −0,73 | +1,33 | 58 % |

(Predvolený beh zopakoval validačnú MAE z ladenia, 6,141 → 6,143.)

* **Výmena straty ani nižší lr podhodnocovanie neodstránia.** Strata MAE dá rovnakú validačnú MAE (rozdiel 0,002 min) a priemer chyby
  zmenší iba o 0,24 min. Huber s δ = 1 (≈ σ_y) a L1 sa správajú podobne: obe pri veľkých chybách
  rastú lineárne a mieria k mediánu, takže zriedkavé vrcholy ťahajú predpoveď nahor slabo. Strata
  teda rolu hrá (3.7), ale Huber a L1 sa v nej nelíšia.
* **Nižší lr** zmenší priemer chyby na −0,73, ale iba tak, že posunie celú predpoveď nahor: medián
  chyby stúpne na +1,33 min a model nadhodnotí 58 % hodín. Validačná MAE je o 0,16 min horšia (v rámci
  rozptylu seedov 0,2–0,3 min, ale v rovnakom smere ako v ladení, 4.2).
* **Dôvod je tvar cieľa spolu so stratou, ktorá mieri k mediánu.** Na validácii je medián chyby kladný (model typickú hodinu mierne
  nadhodnotí) a priemer záporný – záporný priemer teda nerobia „bežné“ hodiny, ale niekoľko veľkých
  vrcholov (60–110 min), ktoré nepredpovie žiadny model. Hodinový cieľ je silne zošikmený doprava (medián 4,2 vs. priemer 7,3 min, 1.3)
  a strata typu L1/Huber odhaduje niečo bližšie k mediánu než k priemeru. Na teste (november–december)
  je navyše medián chyby záporný, teda testovacie mesiace majú o niečo vyššie typické meškanie ako
  validácia – posun rozdelenia, ktorý ladenie nevidí.
* **Dôsledok:** posun predpovede o konštantu nepomôže – posun o priemer zhorší testovú MAE na
  6,76 / 7,19 / 7,78 a posun o medián ju pri CNN-LSTM zlepší iba o 0,01–0,05 min (pri všetkých modeloch 0,02–0,09, 3.7). Podhodnocovanie vrcholov
  je vlastnosť úlohy (dáta + MAE ako hlavná metrika), nie chyba tréningu. Ak by bolo cieľom
  zachytiť vrcholy, treba inú stratu (MSE, kvantilová strata pre horné kvantily) a hodnotiť RMSE
  alebo chybu nad prahom – za cenu horšej MAE.

## 4.8 Prečo sa modely líšia: graf, mriežka a poradie priestoru a času

*Tabuľka 4.12: Ako tri modely spracujú priestor a čas.*

| | TGCNSkip | ConvLSTM | CNN-LSTM |
|---|---|---|---|
| reprezentácia priestoru | graf 6 letísk, susednosť = počet letov | mriežka 17 × 9, susednosť = vzdialenosť buniek | mriežka 17 × 9, po poolingu 4 × 2 a sploštení vektor |
| kde sa stretne priestor a čas | v každom kroku GRU (grafová konvolúcia na vstupe) | v každom kroku (konvolúcia v bránach LSTM) | až po priestore: najskôr CNN na každú hodinu, potom LSTM |
| stav v čase | 6 vektorov (jeden na letisko) | mapa 17 × 9 × 32 | jeden vektor 64 čísel pre celú mapu |
| poloha letiska | priamo uzol | zachovaná v mape | stratí sa pri sploštení, model si ju musí naučiť z váh |
| parametre | 12 635 | 381 155 | 92 178 |

* **TGCNSkip vyhráva, lebo jeho reprezentácia sedí s úlohou:** predpovedáme 6 čísel pre 6 letísk
  a meškanie sa šíri po letoch (2.8), teda presne po hranách grafu `flights`. Väčšina zo 153 buniek
  mriežky letisko nemá, takže mriežkové modely sa musia naučiť, že dôležitých je iba 6 buniek.
* **ConvLSTM** zachová polohu a lokálne susedstvo, ale jadro 5 × 5 mieša bunku letiska s prázdnym
  okolím (vyhladenie, 3.11) a 381 tisíc parametrov sa na ≈ 5 800 oknách rýchlo preučí (najlepšia
  epocha 3–4).
* **CNN-LSTM** stratí presnú polohu pri sploštení, no pri 6 pevných letiskách to až tak nevadí: Dense
  vrstva sa naučí, ktoré pozície vo vektore patria ktorému letisku. LSTM pracuje s malým vektorom
  (64 čísel), model sa preučí pomalšie ako ConvLSTM a pri h = 3–6 je lepší. Platí za to tam, kde je
  poloha podstatná: pri informácii z okolia (E2, 4.6) a pri krátkodobých lokálnych udalostiach (h = 1,
  hmla).

## 4.9 CNN-LSTM: výhody a obmedzenia

**Výhody**
* Jednoduchý a lacný na tréning: 92 tisíc parametrov, 4–5 min na beh na notebookovom GPU, stabilný
  medzi seedmi (sm. odch. MAE ≤ 0,04 min na foldoch).
* Na foldoch lepší ako VARX pri každom horizonte (o 0,28–0,54 min) a pri h = 3–6 lepší ako ConvLSTM.
* Ladenie ukázalo, že výsledok nezávisí od hĺbky kódera ani veľkosti vektora (rozdiely v rámci
  rozptylu seedov).

**Obmedzenia**
* **Stráca polohu:** sploštenie a pooling zlúčia susedné letiská (SFO/SJC) a informáciu z okolia (E2)
  model nevyužije. Posledný riadok mriežky (SAN) prvý pooling zahodí (4.1).
* **Horší ako TGCNSkip** na foldoch pri každom horizonte (o 0,18–0,63 min) pri 7× viac parametroch.
* **Zlé počasie a vrcholy:** pri silnom daždi a snehu nie je lepší ako VARX; RMSE pri h = 1 je vyššia
  ako pri VARX a vrcholy meškania podhodnocuje (4.7).
* **Dĺžka okna L** sa netestovala: L = 24 je spoločné pre všetky modely, aby mali rovnaké testovacie
  okná. Experiment s iným L by vyžadoval aj nové baseline a modely C.
* Konfigurácia bola ladená na hlavnom rozdelení, ktorého validačné mesiace (september–október) ležia
  v testoch Q3 a Q4 – foldy nie sú od výberu úplne nezávislé. Q4 sa navyše prekrýva s hlavným testom.

## 4.10 Hypotézy H1–H8 pre všetky tri modely

Verdikty pre CNN-LSTM sú z tejto kapitoly, pre TGCN a ConvLSTM odkaz na kapitolu 3. Finálnu tabuľku
so spojením na analýzu preberá kapitola 5.

*Tabuľka 4.13: Hypotézy H1–H8 pre všetky tri modely.*

| # | Hypotéza (skrátene) | TGCN / TGCNSkip | ConvLSTM | CNN-LSTM |
|---|---|---|---|---|
| H1 | najťažší dážď v SFO, LAX a hmla v SEA | 3.7 | – | **platí** (dážď SFO 9,4–12,1, LAX 8,4–12,6, hmla SEA 11,0 vs. Jasno 5–6 min) |
| H2 | `adj_flights` aspoň taký dobrý ako `dist`, `chain` | 3.6 | – | – |
| H3 | graf vs. A = I: malý rozdiel celkovo | 3.6 | – | – |
| H4 | priestor pomôže SAN/LAX pri daždi v SFO | 3.6 | – | – |
| H5 | E2 zlepší LAX, SAN pri h = 6 | – | **nepotvrdená** (náznak iba na foldoch, −0,10; architektúra E1 ≠ E2) | **nepotvrdená** (E2 horší, +0,05 až +0,31) |
| H6 | spojený priestor a čas ≥ CNN-LSTM | **platí** (lepší všade alebo rovnaký) | **čiastočne** (lepší iba pri h = 1) | – |
| H7 | zlepšenie oproti VARX malé | platí (−0,6 až −0,9 min) | platí (−0,3 až −0,8 min) | **platí** (−0,3 až −0,9 min) |
| H8 | o snehu sa nedá urobiť záver | platí | platí | **platí** (CI 3–6 min, vyššia MAE ako VARX) |

---

### Reprodukcia

```bash
py -3.11 -m src.grid.build_grid               # X_grid.npy, X_grid_E2.npy (~5 s, nie sú v gite)
py -3.11 -m src.models.cnn_lstm.tune          # ladenie 12 × E1/E2 -> cnnlstm_tuning.csv (~2 h na GPU)
py -3.11 -m src.models.cnn_lstm.train --variant E1 E2 --split main Q1 Q2 Q3 Q4 --seeds 42 43 44   # 30 behov
py -3.11 -m src.models.cnn_lstm.bias          # Huber vs. MAE vs. lr 3e-4 -> cnnlstm_bias.csv (~15 min)
py -3.11 -m src.models.cnn_lstm.compare       # všetky tabuľky D_* tejto kapitoly (~20 s)
py -3.11 -m src.models.cnn_lstm.figures       # obrázky 4.1 a 4.2 -> results/figures/D/ (po compare)
```

CNN-LSTM potrebuje navyše `keras` 3 a `torch` (backend `KERAS_BACKEND=torch` nastaví `model.py`).
Bootstrap a seedy sú pevné, takže tabuľky vyjdú pri každom spustení rovnako.
