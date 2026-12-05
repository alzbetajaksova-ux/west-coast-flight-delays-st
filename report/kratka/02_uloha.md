# 2 Formulácia úlohy a hodnotenie

*Osoba C.*

**Úloha.** Z okna posledných 24 hodín príznakov všetkých letísk predikujeme meškanie odletov všetkých
6 letísk naraz na tri horizonty (priama viachorizontová predikcia):

  ŷ<sub>t+h</sub> = f( X<sub>t−23</sub>, …, X<sub>t</sub> ),  X<sub>t</sub> ∈ ℝ<sup>6 × 22</sup>,  h ∈ {1, 3, 6}

**Prečo práve táto úloha** (vyplýva z analýzy v kapitole 1):

* *Hodina* je najkratší krok, pri ktorom má cieľ zmysel. Udalosti počasia trvajú v mediáne 1 h a pri
  dennom priemere by sa ich účinok stratil.
* *Horizonty 1–6 h* ležia v pásme, kde meškanie ešte „pamätá“ minulosť (ACF anomálie 0,42 → 0,23).
  Pri dlhšom horizonte by model predpovedal už len sezónny profil.
* *Iba pozorované počasie do času t*, lebo budúce namerané počasie v čase predikcie nepoznáme.
  Účinok počasia sa kumuluje 2–4 h, takže minulé počasie stačí.
* *Priestorovo-časová úloha:* účinok počasia je vlastnosťou letiska, počasie sa presúva zo severu na
  juh, meškania sa šíria po letoch a priestor a čas sa nedajú oddeliť (1.5, 1.6).

**Dve reprezentácie toho istého vstupu.** TGCN dostane **graf** 6 letísk × 22 príznakov. ConvLSTM
a CNN-LSTM dostanú **mriežku** 17 × 9 buniek po 1° (32–49° s. š., 125–116° z. d.):

* **E1** (23 kanálov) – tých istých 22 príznakov v bunkách letísk a maska letísk. Nesie presne tú istú
  informáciu ako graf, líši sa iba spôsob, akým model priestor spracuje.
* **E2** (32 kanálov) – E1 a navyše počasie zo všetkých 227 staníc regiónu (86 buniek). Rozdiel E2 − E1
  meria prínos počasia mimo letísk (H5).

**Férové porovnanie.** Všetky modely majú rovnaké okná, rozdelenia aj normalizáciu (parametre iba
z tréningu) a predikcie ukladajú v spoločnom formáte, z ktorého ich hodnotí jeden spoločný modul.
Každý model sme ladili s **rovnakým rozpočtom**: 12 konfigurácií, 1 seed, výber podľa validačnej MAE,
test sa pri ladení nečíta. Vybraná konfigurácia sa potom natrénuje s 3 seedmi a ich predikcie sa
spriemerujú (ensemble).

**Hodnotenie.**

* **Metriky:** MAE a RMSE v minútach len na platných hodinách, podľa horizontu, kategórie počasia
  a letiska. Hlavný test má 6 595 platných letisko-hodín na horizont, foldy spolu 40 405.
* **Neistota:** 95 % interval z blokového bootstrapu po dňoch [6], lebo susedné hodiny nie sú nezávislé.
* **Porovnanie dvoch modelov:** párový rozdiel ΔMAE = A − B (záporný = A je lepší) s párovým
  bootstrapom a test Diebolda–Mariana [7] na tých istých hodinách. Párový test je silnejší ako
  porovnanie samostatných intervalov, lebo chyba silne závisí od dňa.
