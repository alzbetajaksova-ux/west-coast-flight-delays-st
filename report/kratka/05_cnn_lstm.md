# 5 CNN-LSTM a porovnanie troch modelov

*Osoba D. Kód `src/grid/`, `src/models/cnn_lstm/`.*

## 5.1 Implementácia

CNN-LSTM [16] spracuje **najskôr priestor, potom čas**. Konvolučný kóder (CNN) zhrnie mapu každej
hodiny do jedného vektora a LSTM [12] potom spracuje postupnosť 24 takých vektorov.

*Tabuľka 5.1: Architektúra CNN-LSTM (Keras 3 [15]).*

| Vrstva | Výstup | Úloha |
|---|---|---|
| vstup | 24 × 17 × 9 × C (C = 23 pre E1, 32 pre E2) | okno 24 h mriežky |
| TimeDistributed(Conv2D 3 × 3, 32 + MaxPool 2 × 2) | 24 × 8 × 4 × 32 | lokálne vzory, rovnaké váhy pre každú hodinu |
| TimeDistributed(Conv2D 3 × 3, 64 + MaxPool 2 × 2) | 24 × 4 × 2 × 64 | väčšie oblasti (regióny pobrežia) |
| TimeDistributed(Flatten → Dense 64) | 24 × 64 | vektor „stav regiónu v hodine t“ |
| LSTM 64 | 64 | časová dynamika cez 24 h |
| Dense 18 → 3 × 6 | 3 horizonty × 6 letísk | priama predikcia |

* **Priestor** sa spracuje v každej hodine **samostatne** konvolúciou a poolingom. Po sploštení zostane
  jeden vektor, v ktorom už nie je explicitná poloha letiska; Dense vrstvy sa ju musia naučiť z váh.
* **Čas** spracuje LSTM nad vektormi hodín. Priestor a čas sa teda **nestretnú v jednej bunke** ako pri
  TGCN a ConvLSTM, ale idú za sebou.
* Model má **92 178 parametrov** (E1), resp. 94 770 (E2). Pooling zlúči SFO a SJC do jednej bunky
  a posledný riadok mriežky (SAN) prvý pooling zahodí.
* Tréning: Adam, Huberova strata [14] s maskou platných hodín, skoré zastavenie podľa validácie,
  normalizácia iba z tréningu. Jeden beh trvá ≈ 4,4 min (GPU RTX 4050), medián 15 epoch, najlepšia 7.

**Ladenie** (rovnaký rozpočet 12 konfigurácií, 1 seed): pre E1 aj E2 vyhrala predvolená konfigurácia
(validačná MAE 6,141 a 6,309). Hĺbka kódera 1 / 2 / 3 bloky dala 6,24 / 6,14 / 6,16 min, rozdiely sú
v rámci rozptylu seedov, takže výsledok od detailov architektúry takmer nezávisí.

## 5.2 Výsledky oproti baseline

*Tabuľka 5.2: CNN-LSTM a baseline modely – MAE (min), priemer predikcií 3 seedov.*

| Model | hlavný test h = 1 / 3 / 6 | foldy Q1–Q4 h = 1 / 3 / 6 |
|---|---|---|
| persistence | 8,29 / 9,40 / 10,51 | 8,42 / 9,40 / 10,41 |
| sezónny + AR(1) | 7,53 / 7,88 / 8,19 | 7,35 / 7,62 / 7,80 |
| lineárny VARX | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **CNN-LSTM E1** | **6,43 / 6,86 / 7,39** | **6,30 / 6,68 / 7,10** |
| CNN-LSTM E2 | 6,74 / 7,10 / 7,66 | 6,50 / 6,79 / 7,15 |

* **CNN-LSTM E1 je lepší ako VARX** pri každom horizonte (hlavný test −0,33 / −0,66 / −0,92 min, foldy
  −0,28 / −0,45 / −0,54 min, p < 0,001). **Výhoda rastie s horizontom:** VARX lineárne predlžuje posledné
  hodnoty, kým LSTM sa naučí denný profil a návrat k nemu.
* **RMSE pri h = 1 je horšia ako pri VARX** (10,83 vs. 10,15): model mieri na typickú hodinu a podhodnocuje
  vrcholy (5.5).
* **Stabilita:** smerodajná odchýlka cez seedy ≤ 0,04 min na foldoch. Ensemble je o 0,07–0,10 min lepší
  ako priemerný seed.

## 5.3 Porovnanie troch modelov

*Tabuľka 5.3: Tri modely a VARX – parametre, tréning a MAE (min).*

| Model | vstup | parametre | epochy (najlepšia) | čas/beh | hlavný test h = 1 / 3 / 6 | foldy h = 1 / 3 / 6 |
|---|---|---|---|---|---|---|
| lineárny VARX | 6 × 22 | 57 024 | – | – | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **TGCNSkip `flights`** | graf | **12 635** | 19 (11) | 10,1 min, CPU | **5,89 / 6,78** / 7,41 | **5,67 / 6,50 / 6,92** |
| ConvLSTM E1 | mriežka | 381 155 | 12 (4) | 8,0 min, GPU T4 | 6,35 / 7,05 / 7,51 | 6,16 / 6,80 / 7,22 |
| CNN-LSTM E1 | mriežka | 92 178 | 15 (7) | 4,4 min, RTX 4050 | 6,43 / 6,86 / **7,39** | 6,30 / 6,68 / 7,10 |

Epochy a čas sú mediány z 15 finálnych behov; časy sú z rôzneho hardvéru, iba orientačné.

![Obrázok 5.1](../../results/figures/D/D1_mae_podla_horizontu.png)

*Obrázok 5.1: MAE troch modelov a VARX podľa horizontu: hlavný test (vľavo) a foldy Q1–Q4 (vpravo); priemer predikcií 3 seedov, 95 % CI.*

*Tabuľka 5.4: Párové rozdiely ΔMAE (min, 95 % CI); záporné = prvý model je lepší.*

| A − B | hlavný test h = 1 / 3 / 6 | foldy h = 1 / 3 / 6 |
|---|---|---|
| CNN-LSTM − TGCNSkip | **+0,54** / +0,08 (p = 0,13) / −0,02 (p = 0,68) | **+0,63 / +0,18 / +0,18** |
| CNN-LSTM − ConvLSTM | +0,08 (p = 0,06) / **−0,19** / −0,12 (p = 0,10) | **+0,15 / −0,12 / −0,12** |
| ConvLSTM − TGCNSkip | **+0,46** / **+0,26** / +0,10 (CI −0,02; 0,22) | **+0,48 / +0,30 / +0,30** |

Tučne = p<sub>DM</sub> < 0,001.

* **Všetky tri neurónové modely prekonajú VARX** (p < 0,001), ale iba o **0,3–0,9 min (4–14 % MAE)**.
  Väčšinu predpovede nesie denný profil a posledné hodnoty, ktoré zachytí aj lineárny model (H7).
* **Poradie na foldoch: TGCNSkip < CNN-LSTM ≈ ConvLSTM < VARX.** TGCNSkip je najlepší pri všetkých
  horizontoch so 7× menej parametrami ako CNN-LSTM a 30× menej ako ConvLSTM. Na hlavnom teste pri
  h = 3 a 6 je CNN-LSTM s ním nerozlíšiteľný.
* **CNN-LSTM vs. ConvLSTM:** ConvLSTM je lepší pri **h = 1** (detailný stav mapy zachytí, čo sa deje
  práve teraz), CNN-LSTM pri **h = 3 a 6** (malý vektor stavu, 4× menej parametrov a pomalšie preučenie
  odhadnú denný profil stabilnejšie).

## 5.4 Podľa počasia a prínos počasia z okolia

*Tabuľka 5.5: MAE (min) podľa počasia v cieľovej hodine, foldy Q1–Q4, h = 1 / 3 / 6.*

| Počasie | VARX | TGCNSkip | ConvLSTM | CNN-LSTM |
|---|---|---|---|---|
| Jasno | 6,47 / 6,99 / 7,47 | **5,57 / 6,35 / 6,74** | 6,04 / 6,65 / 7,05 | 6,18 / 6,53 / 6,92 |
| Dážď slabý | 7,24 / 7,88 / 8,47 | **6,17 / 7,17 / 7,74** | 6,83 / 7,50 / 7,98 | 6,89 / 7,38 / 7,90 |
| Hmla | 7,45 / 8,23 / 8,89 | **6,44 / 7,72 / 8,41** | 6,99 / 7,89 / 8,51 | 7,33 / 7,97 / 8,60 |
| Dážď silný | 9,02 / **10,59 / 12,11** | **8,46** / 10,81 / 12,42 | 9,42 / 11,17 / 12,12 | 9,54 / 10,95 / 12,51 |
| Sneh | **8,85 / 9,59 / 9,88** | 9,20 / 10,56 / 10,98 | 9,54 / 10,74 / 10,94 | 10,49 / 11,04 / 10,84 |

![Obrázok 5.2](../../results/figures/D/D2_mae_podla_pocasia.png)

*Obrázok 5.2: MAE troch modelov a VARX podľa počasia v cieľovej hodine, foldy Q1–Q4, h = 1 a h = 6 (95 % CI).*

* **Jasno, slabý dážď, hmla:** všetky neurónové modely sú lepšie ako VARX a TGCNSkip je najlepší.
* **Silný dážď a sneh:** žiadny neurónový model nie je preukázateľne lepší ako VARX; pri snehu je VARX
  dokonca najlepší. Hodín so snehom je málo a tréning foldu Q1 ich neobsahuje (H8). Chyba všetkých
  modelov pri silnom daždi je 1,5–2× vyššia ako za Jasna (H1).
* **E2 − E1 pri CNN-LSTM** (rovnaká architektúra, čisté porovnanie): hlavný test +0,31 / +0,25 / +0,27,
  foldy +0,20 / +0,11 / +0,05 min. **Počasie zo všetkých 227 staníc nepomohlo** a najviac uškodilo práve
  pri silnom daždi. Po dvoch poolingoch a sploštení sa 9 kanálov počasia zmieša do jedného vektora,
  takže model nevie oddeliť „front sa blíži k LAX“ od „prší niekde v regióne“. **H5 sa nepotvrdila.**

## 5.5 Podhodnocovanie vrcholov

Všetky tri modely majú na teste záporný priemer chyby (CNN-LSTM −3,0 / −3,5 / −3,9 min), ale medián
chyby iba −0,6 až −0,9 min a nadhodnotia 44–47 % hodín. Záporný priemer teda spôsobuje niekoľko veľkých
vrcholov (60–110 min), ktoré nepredpovie žiadny model (obr. 4.1). Overili sme to na validácii: strata MAE
namiesto Huberovej dá rovnakú validačnú MAE (6,145 vs. 6,143) a nižší lr iba posunie celú predpoveď nahor
(medián chyby +1,33, horšia MAE 6,304). Posun predpovede o priemernú chybu zhorší testovú MAE na
6,76 / 7,19 / 7,78 min. **Podhodnocovanie vrcholov je vlastnosť úlohy** (cieľ zošikmený doprava a strata,
ktorá mieri k mediánu), nie chyba tréningu.

## 5.6 Prečo sa modely líšia

*Tabuľka 5.6: Ako tri modely spracujú priestor a čas.*

| | TGCNSkip | ConvLSTM | CNN-LSTM |
|---|---|---|---|
| priestor | graf 6 letísk, susednosť = počet letov | mriežka 17 × 9, susednosť = vzdialenosť | mriežka 17 × 9 → pooling 4 × 2 → vektor |
| kde sa stretne priestor a čas | v každom kroku (GCN v bránach GRU) | v každom kroku (konvolúcia v bránach LSTM) | za sebou: CNN na každú hodinu, potom LSTM |
| stav v čase | 6 vektorov (jeden na letisko) | mapa 17 × 9 × 32 | jeden vektor 64 čísel |
| poloha letiska | priamo uzol | zachovaná v mape | stratí sa pri sploštení |
| parametre | 12 635 | 381 155 | 92 178 |
| najlepší pri | všetky horizonty, Jasno, dážď, hmla | h = 1 medzi mriežkovými | h = 3–6 medzi mriežkovými |

* **TGCNSkip vyhráva, lebo jeho reprezentácia sedí s úlohou:** predpovedáme 6 čísel pre 6 letísk
  a meškanie sa šíri po letoch, teda po hranách grafu `flights`. Väčšina zo 153 buniek mriežky letisko
  nemá.
* **ConvLSTM** zachová polohu, ale jadro 5 × 5 mieša bunku letiska s prázdnym okolím a 381 tisíc
  parametrov sa na ≈ 5 800 oknách rýchlo preučí.
* **CNN-LSTM** polohu stratí, pri 6 pevných letiskách to však až tak nevadí. Malý stav a menej
  parametrov ho robia stabilnejším pri dlhšom horizonte. Platí za to tam, kde je poloha podstatná:
  pri počasí z okolia (E2) a pri krátkodobých lokálnych udalostiach (h = 1).
* **Spojenie priestoru a času v jednej bunke samo osebe nestačí** (H6 čiastočne): TGCNSkip je lepší ako
  CNN-LSTM, ConvLSTM však iba pri h = 1. Rozhoduje aj reprezentácia (graf vs. mriežka).

## 5.7 Výhody a obmedzenia CNN-LSTM

**Výhody:** jednoduchý a lacný (92 tisíc parametrov, 4–5 min na notebookovom GPU), stabilný medzi seedmi,
necitlivý na hyperparametre, lepší ako VARX pri každom horizonte a pri h = 3–6 lepší ako ConvLSTM.

**Obmedzenia:** stráca polohu (pooling zlúči SFO a SJC, okraj so SAN sa oreže), počasie z okolia
nevyužije (E2 horší), na foldoch je horší ako TGCNSkip o 0,18–0,63 min pri 7× viac parametroch, pri
silnom daždi a snehu nie je lepší ako VARX a vrcholy podhodnocuje. Dĺžku okna (L = 24) sme nemenili,
aby mali všetky modely rovnaké testovacie okná.
