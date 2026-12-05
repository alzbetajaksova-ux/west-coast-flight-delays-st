# 4 Model 2 – ConvLSTM

*Osoba C. Kód `src/models/convlstm/`.*

## 4.1 Ako ConvLSTM pracuje s priestorom a časom

ConvLSTM [13] je LSTM [12], v ktorom sú násobenia maticou nahradené **konvolúciou**. Vstup X<sub>t</sub>
aj skrytý stav H<sub>t</sub> sú mapy 17 × 9 × kanály:

  i<sub>t</sub>, f<sub>t</sub>, o<sub>t</sub> = σ( W<sub>x</sub> ∗ X<sub>t</sub> + W<sub>h</sub> ∗ H<sub>t−1</sub> + b )  
  C<sub>t</sub> = f<sub>t</sub> ⊙ C<sub>t−1</sub> + i<sub>t</sub> ⊙ tanh( W<sub>xc</sub> ∗ X<sub>t</sub> + W<sub>hc</sub> ∗ H<sub>t−1</sub> + b<sub>c</sub> ),  H<sub>t</sub> = o<sub>t</sub> ⊙ tanh( C<sub>t</sub> )

* **Priestor:** konvolúcia jadrom k × k spája bunku s okolím. Susedstvo určuje **geografická
  blízkosť** na mriežke (obdoba `adj_dist`), nie letová sieť.
* **Čas:** pamäťová bunka C<sub>t</sub> s bránami ako v LSTM.
* **Rozdiel oproti TGCN:** konvolúcia je aj na **skrytom stave**, takže sa informácia medzi bunkami
  šíri v každom kroku aj cez pamäť. Front sa môže v stave „posúvať“ po mape, ešte kým dorazí na letisko.

**Náš model** (Keras 3 [15]): 2 vrstvy ConvLSTM2D s 32 filtrami a jadrom 5 × 5 (SFO a LAX sú ≈ 4 bunky od
seba), potom Conv2D 1 × 1 → mapa predikcií [17 × 9 × 3], z ktorej sa vyberú bunky 6 letísk. Strata je
Huberova [14] s maskou platných hodín, rovnako ako pri CNN-LSTM. Model má **381 155 parametrov** (30×
viac ako TGCNSkip) a je výpočtovo najnáročnejší. Na CPU trvala jedna dávka desiatky sekúnd, preto
ladenie aj 30 finálnych behov bežalo na GPU (Kaggle T4, ≈ 8 min/beh).

**Ladenie** (12 konfigurácií pre E1 aj E2): pre E1 vyhrala predvolená konfigurácia (validačná MAE 6,234),
pre E2 menšia (1 vrstva, 64 filtrov, jadro 3 × 3). ConvLSTM je na hyperparametre citlivejší ako TGCN
(rozpätie ≈ 0,5 vs. 0,23 min) a **rýchlo sa preučí**: najlepšia epocha je väčšinou 3.–4.

## 4.2 Výsledky a porovnanie s TGCN

*Tabuľka 4.1: ConvLSTM a TGCNSkip – MAE (min), priemer predikcií 3 seedov.*

| Model | parametre | hlavný test h = 1 / 3 / 6 | foldy Q1–Q4 h = 1 / 3 / 6 |
|---|---|---|---|
| lineárny VARX | 57 024 | 6,76 / 7,52 / 8,31 | 6,59 / 7,13 / 7,63 |
| **TGCNSkip `flights`** | 12 635 | **5,89 / 6,78 / 7,41** | **5,67 / 6,50 / 6,92** |
| ConvLSTM E1 | 381 155 | 6,35 / 7,05 / 7,51 | 6,16 / 6,80 / 7,22 |
| ConvLSTM E2 | 221 635 | 6,51 / 7,09 / 7,65 | 6,30 / 6,82 / 7,18 |

* **ConvLSTM prekoná VARX** pri každom horizonte (foldy −0,43 / −0,34 / −0,42 min, p < 0,001).
* **TGCNSkip je lepší ako ConvLSTM** (foldy +0,48 / +0,30 / +0,30 min v prospech TGCNSkip, p < 0,001), a to
  s 30× menej parametrami. Na hlavnom teste pri h = 6 sú nerozlíšiteľné (+0,10, CI −0,02; 0,22): čím
  ďalší horizont, tým menej záleží na architektúre a tým viac na sezónnom profile.
* **Stabilita:** ConvLSTM E1 má na hlavnom teste smerodajnú odchýlku cez seedy až 0,41 min pri h = 1
  (jeden seed sa zastavil po 1. epoche), TGCNSkip iba 0,06. Ensemble 3 seedov tento rozptyl tlmí.
* **E2 nepomohol** (E2 − E1 na foldoch +0,14 / +0,02 / −0,04 min). E1 a E2 však majú pri ConvLSTM inú
  vybranú architektúru; pri rovnakej architektúre bola validačná MAE E1 6,23 a E2 6,33 min.

![Obrázok 4.1](../../results/figures/C/C5_priklad_sfo.png)

*Obrázok 4.1: SFO pri daždi 20.–23. 11. 2018 – skutočné meškanie a predikcie; (a) h = 1, štandardný TGCN vs. TGCNSkip a VARX, (b) h = 3, graf vs. mriežkové modely.*

**Príklad SFO** (obr. 4.1): počas dažďa vyskočí meškanie z ≈ 5 na 60–110 min. Všetky modely nárast
zachytia s oneskorením 1–3 h a **podhodnotia vrchol**. Pri h = 3 a vrchole 111 min predikuje TGCNSkip
≈ 50, VARX ≈ 49, ConvLSTM ≈ 45 a CNN-LSTM ≈ 44 min. Štandardný TGCN je „pritiahnutý“ k susedom, kde
nepršalo (oversmoothing). ConvLSTM je počas celého dňa najviac vyhladený, lebo konvolúcia 5 × 5 mieša
bunku SFO s okolím.

## 4.3 Rozdiely architektúr: graf vs. mriežka

*Tabuľka 4.2: TGCN a ConvLSTM – rozdiely architektúr.*

| | TGCNSkip (graf) | ConvLSTM (mriežka) |
|---|---|---|
| priestor | zadaný maticou → vieme testovať, ktorý mechanizmus platí | geografická blízkosť, susedstvo = jadro k × k |
| vstupná informácia | iba 6 letísk | celá mapa, vo variante E2 aj počasie mimo letísk |
| spojenie priestoru a času | GCN na vstupe v bránach GRU | konvolúcia na vstupe aj na skrytom stave |
| parametre | 12 635 | 381 155 |
| výpočet | minúty na CPU | GPU nutné |
| stabilita | sm. odch. ≤ 0,08 min | do 0,41 min, preučenie po 3–4 epochách |
| foldy h = 1 / 3 / 6 | **5,67 / 6,50 / 6,92** | 6,16 / 6,80 / 7,22 |

**Prečo vyhral graf.** Úloha má iba 6 cieľových bodov. Mriežka 17 × 9 = 153 buniek ich obsahuje 6
a zvyšok sú nuly (E1) alebo riedke počasie (E2), takže ConvLSTM míňa kapacitu na mapu, z ktorej sa
predikuje iba v 6 bunkách. Graf pracuje priamo s letiskami a s ich vzťahom cez lety. Rozhodujúca bola
aj skip cesta: štandardný TGCN bol pri h = 1 horší ako ConvLSTM (6,61 vs. 6,35 min, ensemble). Spoločný
záver pre obe reprezentácie: **priestorová informácia pomáha iba vtedy, keď ju model vie oddeliť od
vlastného signálu letiska**.

**Výhody ConvLSTM:** zachová polohu aj lokálne susedstvo, vidí celú mapu (aj počasie mimo letísk) a vie
šíriť informáciu po mape cez stav. **Obmedzenia:** veľa parametrov pri ≈ 5 800 tréningových oknách,
rýchle preučenie, vyhladzovanie bunky letiska s okolím, nutnosť GPU a susedstvo podľa vzdialenosti
namiesto letovej siete.
