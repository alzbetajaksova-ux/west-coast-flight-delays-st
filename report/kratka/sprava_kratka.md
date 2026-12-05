# Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM

*Predikcia hodinového meškania odletov na 6 letiskách západného pobrežia USA (2018) – skrátená verzia na obhajobu*

# Úvod

Predikujeme **priemerné hodinové meškanie odletov** na šiestich letiskách západného pobrežia USA –
SEA, PDX, SFO, SJC, LAX, SAN (zo severu na juh) – v roku 2018 na **1, 3 a 6 hodín dopredu** a skúmame,
ako ho ovplyvňuje počasie. Porovnávame tri modely, ktoré spracúvajú priestor a čas rôzne: **TGCN**
(graf letísk), **ConvLSTM** (mriežka regiónu) a **CNN-LSTM** (najskôr priestor, potom čas).

Odpovedáme na dve otázky: **ako počasie ovplyvňuje meškania v priestore a čase** a **ktorý model je
najpresnejší pri akom počasí**.

*Tabuľka 0.1: Body zadania a kde sú v dokumentácii.*

| Bod zadania | Body | Kapitola |
|---|---|---|
| Analýza dát: obsah, charakteristiky, priestorové a časové vlastnosti, vzory, závery | 16 | 1 |
| Model 1 – TGCN: vhodný problém, tréning, vyhodnotenie, priestor a čas, výhody a obmedzenia | 3,5 | 2, 3 |
| Model 2 – ConvLSTM: rovnaký problém, porovnanie s TGCN, rozdiely architektúr | 3,5 | 4 |
| CNN-LSTM: implementácia, porovnanie architektúry a výsledkov s TGCN a ConvLSTM | 7 | 5 |

**Hlavné výsledky.** Počasie zvyšuje meškanie **lokálne a s oneskorením 2–4 h**, prevažne nepriamo cez
zníženú kapacitu letiska a meškajúce lietadlá. Meškania sa šíria **po letoch, nie podľa vzdialenosti**.
Najpresnejší je **TGCN s grafom letov** (naša úprava TGCNSkip): MAE 5,67 / 6,50 / 6,92 min pri h = 1 / 3 / 6
oproti 6,59 / 7,13 / 7,63 min lineárneho VARX. Všetky tri neurónové modely prekonajú VARX za Jasna,
pri slabom daždi a v hmle. Pri silnom daždi a snehu nie je od VARX preukázateľne lepší žiadny z nich.

**Rozdelenie práce.** Osoba A – dáta, časová analýza, baseline modely; osoba B – priestorová analýza
a hypotézy; osoba C – formulácia úlohy, hodnotenie, TGCN a ConvLSTM; osoba D – mriežka, CNN-LSTM
a porovnanie modelov; záver B a D. Podrobnú verziu s odvodeniami a všetkými tabuľkami obsahuje
`report/sprava.md` v repozitári; tu sú iba kľúčové výsledky. Ak nie je uvedené inak, chyby sú MAE
v minútach a intervaly sú 95 % intervaly blokového bootstrapu po dňoch.


# 1 Analýza dát

*Osoby A (časová analýza) a B (priestorová analýza).*

## 1.1 Dáta a ich spracovanie

*Tabuľka 1.1: Zdrojové dáta.*

| Dataset | Rozsah | Po filtri na 6 letísk |
|---|---|---|
| Lety BTS On-Time Performance 2018 [1] | 7 206 195 letov, 109 stĺpcov | 1 323 693 letov, z toho 745 226 odletov |
| Udalosti počasia 2016–2022 [2] | 8 627 181 udalostí, celé USA | 16 761 udalostí na letiskách (2 143 v roku 2018); 227 staníc regiónu pre mriežku |

Oba datasety sa prekrývajú iba v roku **2018**. Ďalšie roky počasia slúžia na posúdenie, či bol rok 2018
typický. Kľúčové kroky spracovania:

* Časy letov sme prepočítali na UTC so zmenou času a `DepDelay` sme orezali na [−60, 360] min. Orezanie
  sa týka 934 letov, ktoré by inak posunuli priemer celej hodiny o desiatky minút.
* **Cieľ** *y* je priemerný `DepDelay` odletov z letiska v danej hodine (8 760 h × 6 letísk). Hodina je
  platná, ak má aspoň 3 odlety; platných je 77,9 % hodín, neplatné sú hlavne noci.
* **Počasie** na letisku po hodinách: typy udalostí, závažnosť, zrážky, čas od poslednej udalosti.
  Každá hodina dostane kategóriu Jasno, Dážď slabý, Dážď stredný/silný, Hmla alebo Sneh.
* **Dátový kontrakt** spoločný pre všetky modely: príznaky `X_nodes` [8760, 6, 22] (počasie, počet
  letov, minulé meškanie, meškanie príletov, kalendár), cieľ, maska a kategória počasia.
* **Rozdelenie:** tréning január–august, validácia september–október, **hlavný test november–december**,
  medzery 30 h. Hlavný test neobsahuje sneh, preto modely hodnotíme aj na **4 štvrťročných foldoch**,
  ktoré spolu pokryjú celý rok.

## 1.2 Obsah a charakteristiky

* **Meškanie je silne šikmé.** Medián `DepDelay` je −2 min, priemer 8,1 min, šikmosť 9,8. Lety meškajúce
  viac ako 60 min (5,2 %) tvoria **57 % všetkých minút meškania**. Hodinový cieľ má priemer 7,3 min
  a medián 4,2 min, preto hodnotíme MAE aj RMSE.
* **Letiská sa líšia:** najvyššie meškanie má SFO (10,9 min), najnižšie PDX (4,4 min). Malé letiská
  (PDX, SJC) majú v hodine medián iba 9 odletov, preto je ich cieľ zašumenejší.
* **Počasie spôsobuje meškanie hlavne nepriamo.** Minúty meškania podľa BTS pripadajú na meškajúce
  lietadlo z predchádzajúceho letu (41,3 %), dopravcu (30,8 %), riadenie prevádzky NAS (26,0 %)
  a priamo na počasie iba **1,7 %**.
* **Počasie je zriedkavé:** v roku 2018 je 36 205 platných hodín Jasna, 2 660 slabého dažďa,
  301 silného dažďa, 1 698 hmly a iba **61 hodín snehu** (SEA a PDX, február). Hmla dominuje v LAX.

## 1.3 Časové vlastnosti

![Obrázok 1.1](../../results/figures/A/A2_profily.png)

*Obrázok 1.1: Denný, týždenný a ročný profil meškania odletov a počasia (2018).*

* **Denný profil:** meškanie rastie z −1,3 min o 5:00 na 11,9 min o 13:00 a vysoké ostáva do večera,
  lebo sa prenáša z letu na let. **Týždeň:** najhorší je piatok (10,5 min), najlepšia sobota (5,8 min).
* **Rok:** najhorší je august (12,9 min) takmer bez počasia, najlepší september (4,8 min). Sezónnosť
  meškania sa teda **nedá vysvetliť miestnym počasím** (vyťaženosť siete).
* **Autokorelácia:** ACF pri posune 1 h je 0,45 (PDX 0,18, SFO 0,71) a má vrcholy pri 24 h a 48 h.
  Po odčítaní denného a týždenného profilu ostáva ACF anomálie 0,42 pri 1 h a 0,23 pri 6 h. Krátka
  pamäť teda odznie približne za pol dňa a PACF zodpovedá procesu AR(2). Z toho plynie **okno L = 24 h**
  a horizonty 1–6 h. Rada je stacionárna okolo sezónneho profilu (testy ADF a KPSS).

## 1.4 Vplyv počasia v čase

*Tabuľka 1.2: Meškanie podľa kategórie počasia (2018); anomália = y mínus priemer pre letisko × hodinu × deň v týždni.*

| Kategória | Platných hodín | Priemer *y* (min, 95 % CI) | Anomália (min) |
|---|---|---|---|
| Jasno | 36 205 | 7,0 (6,9–7,1) | −0,4 |
| Dážď slabý | 2 660 | 8,0 (7,5–8,5) | +1,8 |
| Hmla | 1 698 | 10,2 (9,4–11,1) | +3,5 |
| Sneh | 61 | 12,2 (9,2–15,3) | +6,0 |
| Dážď stredný/silný | 301 | 15,9 (13,6–18,4) | +9,1 |

![Obrázok 1.2](../../results/figures/A/A3_event_study.png)

*Obrázok 1.2: Anomália meškania okolo začiatku a konca epizódy počasia.*

* **Účinok sa kumuluje s oneskorením:** pri silnom daždi je anomália +2,8 min po 1 h, +5,8 po 2 h
  a +8,3 po 4 h. Po konci dažďa doznieva ešte približne 4 h, pri hmle a slabom daždi približne 3 h.
* Korelácia počasia s meškaním je na SEA a SFO vyššia s posunom 3 h ako bez posunu. Počasie
  pozorované do času T teda nesie informáciu o meškaní v T + 1 až T + 3 h, takže **predikcia iba
  z minulého počasia má zmysel**.
* **Rok 2018 je typický tvarom sezóny, ale suchší** (o 12 % menej udalostí). Testovací november bol
  v oblasti SFO mimoriadne daždivý, preto hlavný test obsahuje veľa dažďa.

## 1.5 Priestorové vlastnosti

![Obrázok 1.3](../../results/figures/B/B2_mapa_letisk.png)

*Obrázok 1.3: Vľavo letiská (veľkosť = počet odletov, farba = priemerné meškanie, hrany = lety medzi letiskami) a meteostanice regiónu, vpravo skladba počasia po letiskách (2018).*

**Účinok počasia je lokálny.** Rovnaké počasie má na rôznych letiskách úplne iný účinok (obr. 1.4).
Slabý dážď je v SFO +14,5 min a silný +21,3 min, hmla v SEA +13,5 min. Hmla v LAX (581 h) ani v SJC
nemá účinok a PDX je na počasie takmer necitlivé. Interakcia letisko × počasie je vysoko významná:
F(15, 364) = 5,5, p ≈ 4·10⁻¹⁰.

![Obrázok 1.4](../../results/figures/B/B1_ucinok_pocasia_po_letiskach.png)

*Obrázok 1.4: Účinok počasia na anomáliu meškania podľa letiska a kategórie (95 % CI).*

**Matice susednosti pre TGCN:** `adj_chain` (reťazec SEA–PDX–SFO–SJC–LAX–SAN zo zadania), `adj_dist`
(Gaussovo jadro vzdialenosti, σ = 501 km; rozpadne sa na {SEA, PDX} a Kaliforniu) a `adj_flights`
(počet letov medzi letiskami). Najsilnejšia hrana je SFO–LAX (≈ 15 150 letov ročne v každom smere),
kým SFO a SJC (49 km) nemajú medzi sebou ani jeden let.

*Tabuľka 1.3: Priestorová štruktúra počasia a meškania (Mantelov test [3], panelové Moranovo I [4], semivariogram [5]).*

| Ukazovateľ | Počasie | Meškanie (anomália) |
|---|---|---|
| Mantel r so vzdialenosťou (p) | 0,78 (0,004); dážď 2016–2022: 0,96 | 0,52 (0,036) |
| matica, ktorá najlepšie zodpovedá korelácii | `adj_dist` (r = 0,93) | **`adj_flights`** (r = 0,61) |
| panelové Moranovo I so spoločným šokom | 0,29 (p = 0,003, `adj_dist`) | 0,25 (p = 0,024, `adj_flights`) |
| panelové Moranovo I bez spoločného šoku | **0,07 (p = 0,019)** | **−0,19 (p = 0,20)** |
| semivariogram γ pri 49 km → nad 500 km | 0,55 → 0,95–0,98 | 0,83 → 0,72–0,81 (plochý) |

![Obrázok 1.5](../../results/figures/B/B3_korelacie_vs_vzdialenost.png)

*Obrázok 1.5: Korelácia medzi letiskami podľa vzdialenosti – pri počasí výrazne klesá, pri meškaní slabo.*

* **Počasie je priestorový proces** s dosahom ≈ 500 km: blízke letiská majú podobné počasie aj po
  odstránení toho, čo je spoločné celému pobrežiu.
* **Meškania sa hýbu spolu hlavne cez spoločný šok** celej siete, ktorý vysvetľuje 36 % rozptylu
  hodinových anomálií. Po jeho odstránení priestorová autokorelácia meškaní zmizne a semivariogram je
  vo vzdialenosti plochý.
* **Advekcia:** zrážky sa pozdĺž pobrežia posúvajú zo severu na juh rýchlosťou ≈ 40–50 km/h (SFO → LAX
  13 h, LAX → SAN 4 h), a to v každom zo 7 rokov.
* **Meškanie je priestorovo-časovo neseparabilné** (index 0,093, CI 0,016–0,148). Priestor a čas sa
  teda nedajú modelovať oddelene, čo zvýhodňuje modely, ktoré ich spájajú v jednej bunke.

## 1.6 Šírenie meškaní po letoch a príčiny

* **Rotácie lietadiel** (564 430 párov prílet → ďalší odlet): ak lietadlo priletí s meškaním > 15 min,
  odletí s meškaním > 15 min v **63 %** prípadov, pri včasnom prílete iba v 7,7 %.
* **Prenos počasia cez lietadlá** (obr. 1.6): ak lietadlo prišlo zo SFO, kde pršalo, odlet zo SAN mešká
  o **+29,6 min** (CI 23,4; 36,1) a z LAX o +17,4 min, hoci je v SAN a LAX Jasno. Tento prenos zodpovedá
  letovej sieti (Mantel s `adj_flights` r = 0,60, p = 0,044), nie vzdialenosti (r = −0,07). V hodinovom
  priemere sa však rozriedi (r ≤ 0,07), lebo z letiska s počasím priletí za hodinu iba pár lietadiel.
* **Prečo je priamy podiel počasia iba 1,7 %:** počasie, ktoré zníži kapacitu, sa účtuje ako NAS. Pri
  silnom daždi v SFO je to 80 % nadbytočných minút príletov a prenos sa účtuje ako meškajúce lietadlo.
  Širší odhad podielu počasia je **4,4 %** minút.

![Obrázok 1.6](../../results/figures/B/B8c_prenos_pocasia_cez_lietadla.png)

*Obrázok 1.6: Prenos počasia cez lietadlá: zmena meškania odletu z letiska j podľa počasia na letisku, odkiaľ lietadlo prišlo.*

## 1.7 Závery analýzy a hypotézy pre modely

1. Cieľ je šikmý a zašumený; má silný denný a týždenný cyklus a krátku pamäť (≈ 6 h).
2. Počasie zvyšuje meškanie **lokálne** (dážď v SFO, hmla v SEA) a **s oneskorením** 2–4 h.
3. Počasie pôsobí **nepriamo** (NAS, meškajúce lietadlá); priamo tvorí 1,7 % minút, širšie 4,4 %.
4. Počasie je priestorový proces podľa vzdialenosti; meškania sa hýbu spolu cez spoločný šok
   a kde sa šíria, šíria sa **po letoch**.
5. Priestor a čas sú pri meškaní neseparabilné.

*Tabuľka 1.4: Hypotézy, ktoré analýza dala modelom (verdikty v kapitole 6).*

| # | Hypotéza |
|---|---|
| H1 | Najväčšie chyby budú pri daždi v SFO a LAX a pri hmle v SEA; hmla v LAX a SJC a počasie v PDX budú „ľahké“. |
| H2 | TGCN s `adj_flights` bude aspoň taký dobrý ako s `adj_dist` a `adj_chain`. |
| H3 | Graf oproti A = I (bez grafu) pomôže celkovo málo, hlavne v hodinách s počasím. |
| H4 | Priestor pomôže LAX a SAN pri daždi v SFO pri horizontoch 3–6 h. |
| H5 | Počasie z okolitých staníc (mriežka E2) zlepší LAX a SAN pri h = 6. |
| H6 | Modely so spojeným priestorom a časom (TGCN, ConvLSTM) budú aspoň také dobré ako CNN-LSTM. |
| H7 | Zlepšenie oproti lineárnemu VARX bude malé (počasie tvorí ≈ 4 % minút). |
| H8 | O snehu (61 h, iba fold Q1) sa nedá urobiť spoľahlivý záver. |

## 1.8 Baseline modely

*Tabuľka 1.5: Baseline modely na hlavnom teste, MAE (min).*

| Model | h = 1 | h = 3 | h = 6 |
|---|---|---|---|
| persistence (posledná hodnota) | 8,29 | 9,40 | 10,51 |
| sezónny priemer (letisko × hodina × deň) | 8,62 | 8,62 | 8,62 |
| sezónny + AR(1) | 7,53 | 7,88 | **8,19** |
| **lineárny VARX** (Ridge z celého okna 24 × 6 × 22) | **6,76** | **7,52** | 8,31 |

Lineárny VARX (vektorová autoregresia s exogénnymi premennými z prednášok [17]) je **referencia**, ktorú musia neurónové modely prekonať (na foldoch 6,59 / 7,13 / 7,63 min).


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


# 3 Model 1 – TGCN

*Osoba C. Kód `src/models/tgcn/`.*

## 3.1 Ako TGCN pracuje s priestorom a časom

TGCN [10] spája **grafovú konvolúciu** [8] (priestor) s rekurentnou bunkou **GRU** [9] (čas). Letiská
sú uzly grafu a hrany určuje matica susednosti A (1.5). V každom z 24 krokov:

  GCN(X, A) = D̂<sup>−1/2</sup>(A + I)D̂<sup>−1/2</sup> X Θ  
  Z<sub>t</sub> = σ( W<sub>z</sub> [ GCN(X<sub>t</sub>, A) ‖ H<sub>t−1</sub> ] ),  R<sub>t</sub> = σ( W<sub>r</sub> [ GCN(X<sub>t</sub>, A) ‖ H<sub>t−1</sub> ] )  
  H̃<sub>t</sub> = tanh( W<sub>h</sub> [ GCN(X<sub>t</sub>, A) ‖ R<sub>t</sub> ⊙ H<sub>t−1</sub> ] ),  H<sub>t</sub> = Z<sub>t</sub> ⊙ H<sub>t−1</sub> + (1 − Z<sub>t</sub>) ⊙ H̃<sub>t</sub>

* **Priestor:** GCN nahradí príznaky letiska váženým priemerom príznakov jeho a susedov. Váhy sú
  zdieľané všetkými letiskami.
* **Čas:** GRU drží pre každé letisko skrytý stav (32 čísel) a brány rozhodujú, koľko z minulosti
  ponechať. Priestor a čas sa spájajú **v jednej bunke**, čo zodpovedá neseparabilite meškania.

**Náš model** (PyTorch Geometric Temporal [11]): na vstupe 22 príznakov uzla a naučiteľné vnorenie
letiska (aby mohli mať letiská rôznu citlivosť na počasie), 1 vrstva TGCN s 32 jednotkami a na výstupe
MLP na každom uzle pre 3 horizonty. Strata je maskovaná L1 (metrika je MAE a cieľ je šikmý). Tréning:
Adam, skoré zastavenie podľa validácie. Model má 10 139 parametrov (VARX 57 024) a jeden beh trvá
minúty na CPU.

**Ladenie** (12 konfigurácií: skrytý rozmer {16, 32, 64} × dropout {0,1; 0,3} × lr {10⁻³; 3·10⁻⁴}):
vyhrala predvolená konfigurácia (32 jednotiek, dropout 0,1, lr 10⁻³, validačná MAE 5,846). Všetkých 12
konfigurácií leží v rozpätí 0,23 min, takže model je na hyperparametre málo citlivý.

## 3.2 Výsledky a oversmoothing

*Tabuľka 3.1: TGCN a TGCNSkip na hlavnom teste, MAE (min), priemer cez 3 seedy (sm. odchýlka ≤ 0,08 min).*

| Matica | TGCN h = 1 / 3 / 6 | TGCNSkip h = 1 / 3 / 6 |
|---|---|---|
| `flights` | 6,65 / 7,14 / 7,62 | **5,92 / 6,82** / 7,47 |
| `dist` | 6,51 / 7,00 / 7,55 | 5,99 / 6,85 / 7,46 |
| `chain` | 6,68 / 7,10 / 7,57 | 6,00 / 6,86 / **7,45** |
| A = I (bez grafu) | 6,05 / 6,92 / 7,50 | 6,07 / 6,94 / 7,52 |
| *lineárny VARX* | *6,76 / 7,52 / 8,31* | |

**Štandardný TGCN je s každým grafom horší ako bez grafu** (`flights` oproti A = I: +0,59 min pri h = 1,
p < 0,001). Príčinou je **oversmoothing**: vstup ide do brán iba cez grafovú konvolúciu a vlastné
letisko v nej dostane len časť váhy (pri `flights` 0,28 v SFO a 0,29 v LAX). Vlastné meškanie a počasie
letiska sa zmieša so susedmi a model ich už nevie oddeliť. Najviac to škodí práve pri lokálnom počasí:
pri silnom daždi je TGCN `flights` horší ako A = I o 2,7 min.

**Naša úprava TGCNSkip:** brány dostanú navyše vlastné príznaky uzla bez konvolúcie,
[GCN(X<sub>t</sub>, A) ‖ X<sub>t</sub> ‖ H<sub>t−1</sub>], a model má 12 635 parametrov. Skip zlepší každý
graf pri každom horizonte, najviac `flights` (−0,72 min pri h = 1, CI −0,95; −0,53). Pri A = I nezmení nič
(p > 0,39), takže zlepšenie nepochádza z väčšieho počtu parametrov, ale z toho, že vlastný signál letiska
sa už nerozriedi. **TGCNSkip `flights` je finálny model:** oproti VARX −0,87 / −0,73 / −0,86 min na hlavnom
teste a −0,91 / −0,64 / −0,71 min na foldoch (p < 10⁻⁴).

![Obrázok 3.1](../../results/figures/C/C2_oversmoothing.png)

*Obrázok 3.1: Oversmoothing: (a) váha vlastného letiska v GCN, (b) prínos grafu oproti A = I, (c) prínos skip cesty (hlavný test, ΔMAE s 95 % CI).*

## 3.3 Čo TGCN ukázal o priestore a čase

* **H2 platí:** `flights` je pri h = 1 lepší ako `dist` aj `chain` o 0,07 min a pri h = 3–6 nikde nie je
  horší. Meškanie sa šíri po letoch, čo potvrdzuje analýzu.
* **H3 platí iba čiastočne:** graf oproti A = I pomôže na foldoch o 0,06 / 0,11 / 0,09 min (CI pod
  nulou). Prínos je hlavne **za Jasna** a pri h = 1 aj pri silnom daždi (−0,23) a hmle (−0,14). Graf
  teda prenáša najmä **spoločný šok siete**, lokálny účinok počasia model berie z vlastných príznakov
  letiska.
* **H4 sa nepotvrdila:** graf nepomôže LAX ani SAN pri daždi v SFO; všetky intervaly obsahujú 0.
* **Po počasí:** TGCNSkip je lepší ako VARX za Jasna, pri slabom daždi aj hmle (o 0,5–1,1 min). Pri silnom
  daždi pri h = 6 nie je lepší (12,42 vs. 12,11 min, CI obsahuje 0). Pri **snehu** je horší (+1,1 min pri
  h = 6), lebo tréning foldu Q1 neobsahuje ani jednu hodinu snehu. Ide o vlastnosť rozdelenia dát,
  nie modelu (H8).

## 3.4 Výhody a obmedzenia TGCN

**Výhody**

* Priestor zadávame maticou, takže vieme priamo testovať, *ktorý* mechanizmus prevláda (lety alebo
  vzdialenosť) a či priestor vôbec pomáha (A = I).
* Málo parametrov (10–13 tisíc), rýchly tréning na CPU, stabilný medzi seedmi.
* Priestor a čas sú spojené v jednej bunke.

**Obmedzenia**

* Pri malom a hustom grafe (6 uzlov) konvolúcia rozriedi vlastný signál uzla. Štandardný TGCN bez
  skip cesty priestor nevyužije.
* Graf je statický a symetrický, takže nezachytí smer šírenia frontov (sever → juh).
* Graf nevidí počasie mimo letísk; o fronte sa model dozvie, až keď dorazí na niektoré letisko.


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


# 6 Záver

*Osoby B a D.*

## 6.1 Odpovede na otázky

**Ako počasie ovplyvňuje meškania v priestore a čase?**

* **V čase:** účinok počasia sa kumuluje **2–4 h** po začiatku udalosti a po jej konci doznieva ešte 3–4 h. Počasie
  pôsobí prevažne **nepriamo**: znížená kapacita letiska a meškajúce lietadlá, nie samotná príčina
  „weather“ v dátach BTS.
* **V priestore:** účinok je **lokálny** a závisí od letiska (dážď v SFO a LAX, hmla v SEA). Meškania sa
  šíria **po letoch, nie podľa vzdialenosti**. Počasie sa presúva zo severu na juh, ale front zo SFO do
  LAX ide ≈ 13 h, teda dlhšie, ako je náš horizont.
* **Pre predikciu:** počasie vysvetľuje iba malú časť meškania. Všetky modely prekonajú VARX o 0,3–0,9
  min, ale chyba pri silnom daždi je stále 1,5–2× vyššia ako za Jasna.

**Ktorý model je najpresnejší pri akom počasí?** (foldy, tab. 5.5)

* **Jasno, slabý dážď, hmla:** **TGCNSkip** pri všetkých horizontoch; z mriežkových modelov ConvLSTM
  pri h = 1 a CNN-LSTM pri h = 3–6.
* **Silný dážď:** pri h = 1 TGCNSkip, pri h = 3–6 nie je preukázateľne lepší ako VARX žiadny model.
* **Sneh:** najlepší je VARX. Hodín so snehom je iba 61 a tréning foldu Q1 ich neobsahuje, takže
  spoľahlivý záver sa urobiť nedá.

## 6.2 Hypotézy H1–H8

*Tabuľka 6.1: Verdikt hypotéz H1–H8 (sformulované v analýze, tab. 1.4).*

| # | Hypotéza (skrátene) | TGCN | ConvLSTM | CNN-LSTM | Celkovo |
|---|---|---|---|---|---|
| H1 | najťažší dážď v SFO, LAX a hmla v SEA | platí | platí | platí | **platí** |
| H2 | `flights` ≥ `dist`, `chain` | platí (h = 1 o 0,07 lepší) | – | – | **platí** |
| H3 | graf oproti A = I pomôže málo, hlavne pri počasí | malý prínos (−0,06 až −0,11), hlavne za Jasna | – | – | čiastočne |
| H4 | priestor pomôže LAX, SAN pri daždi v SFO | CI obsahujú 0 | – | – | nepotvrdená |
| H5 | E2 zlepší LAX, SAN pri h = 6 | – | náznak iba na foldoch (−0,10) | E2 horší (+0,05 až +0,31) | nepotvrdená |
| H6 | spojený priestor a čas ≥ CNN-LSTM | platí | iba pri h = 1 | – | čiastočne |
| H7 | zlepšenie oproti VARX malé | −0,6 až −0,9 | −0,3 až −0,8 | −0,3 až −0,9 | **platí** |
| H8 | o snehu sa nedá urobiť záver | platí | platí | platí | **platí** |

* **Hypotézy o dátach platia** (H1, H7, H8): analýza správne odhadla, kde budú modely chybovať.
* **Hypotézy o priestorovom prenose počasia neplatia** (H4, H5): pri horizonte do 6 h ani graf, ani
  počasie z okolia nepomohli južným letiskám pri daždi na severe.
* **Hypotézy o architektúre platia čiastočne** (H2, H3, H6): graf letov je správna voľba, ale rozhoduje,
  či model vie **oddeliť vlastný signál letiska od susedov** (skip cesta v TGCNSkip).

## 6.3 Porovnanie troch modelov v skratke

*Tabuľka 6.2: TGCN, ConvLSTM a CNN-LSTM – silné a slabé stránky.*

| | TGCNSkip | ConvLSTM | CNN-LSTM |
|---|---|---|---|
| foldy MAE h = 1 / 3 / 6 | **5,67 / 6,50 / 6,92** | 6,16 / 6,80 / 7,22 | 6,30 / 6,68 / 7,10 |
| parametre | **12 635** | 381 155 | 92 178 |
| silná stránka | sedí s úlohou (6 letísk, šírenie po letoch), lacný, stabilný, interpretovateľný graf | zachová polohu a susedstvo, najlepší mriežkový model pri h = 1 | jednoduchý, rýchly, stabilný, lepší ako ConvLSTM pri h = 3–6 |
| slabá stránka | bez skip cesty oversmoothing; statický symetrický graf; nevidí počasie mimo letísk | veľa parametrov, rýchle preučenie, vyhladzuje vrcholy, GPU | stráca polohu (pooling, sploštenie), E2 nevyužije |

## 6.4 Obmedzenia

* Iba jeden rok (2018) a 6 letísk; hodín so silným dažďom a snehom je málo.
* Iba pozorované počasie do času t, bez predpovede počasia; pri horizonte 6 h by predpoveď mohla pomôcť.
* Konfigurácie sme ladili na hlavnom rozdelení, ktorého validácia (september–október) leží vo foldoch
  Q3 a Q4, takže foldy nie sú od výberu úplne nezávislé.
* Všetky modely podhodnocujú vrcholy meškania; pri cieli „zachytiť vrcholy“ by bolo treba inú stratu
  (MSE, kvantilovú) a hodnotiť RMSE.

## 6.5 Kľúčové body na obhajobu

1. **Úloha:** hodinové meškanie odletov 6 letísk, h = 1 / 3 / 6 h, okno 24 h, rovnaké dáta, okná
   a hodnotenie pre všetky modely (kap. 2).
2. **Analýza → modely:** účinok počasia je lokálny, oneskorený o 2–4 h a malý; meškanie sa šíri po letoch.
   Preto graf `flights`, okno 24 h a horizonty do 6 h; z toho sme odvodili H1–H8.
3. **TGCN:** GCN v bránach GRU, priestor a čas v jednej bunke. Štandardný TGCN je s grafom horší ako
   bez grafu (oversmoothing); naša skip cesta to opravila a TGCNSkip je najlepší model.
4. **ConvLSTM:** konvolúcia v bránach LSTM na mriežke 17 × 9. Lepší ako VARX, horší ako TGCNSkip
   (o 0,3–0,5 min) pri 30× viac parametroch; rýchlo sa preučí a vyhladzuje.
5. **CNN-LSTM:** najskôr CNN na každú hodinu, potom LSTM nad vektormi. Lepší ako VARX (výhoda rastie
   s horizontom), oproti ConvLSTM horší pri h = 1 a lepší pri h = 3–6, horší ako TGCNSkip.
6. **Spoločný záver:** všetky modely prekonajú VARX iba o 0,3–0,9 min; pri silnom daždi a snehu nie
   je lepší ani jeden. Počasie z okolia (E2) nepomohlo.

## 6.6 Pravdepodobné otázky a krátke odpovede

* **Prečo je TGCN bez grafu lepší ako s grafom?** Pri 6 uzloch a hustom grafe má vlastné letisko
  v GCN váhu iba ≈ 0,3 a jeho signál sa zmieša so susedmi (oversmoothing). Skip cesta pridá vlastné
  príznaky priamo do brán GRU.
* **Prečo graf vyhral nad mriežkou?** Predpovedáme 6 čísel; graf pracuje priamo s 6 letiskami a hrany
  `flights` zodpovedajú šíreniu meškaní. Mriežka má 153 buniek, z ktorých iba 6 obsahuje letisko.
* **Rozdiel ConvLSTM a CNN-LSTM?** ConvLSTM spája priestor a čas v každom kroku a drží stav ako mapu;
  CNN-LSTM spracuje priestor každej hodiny zvlášť, zhrnie ho do vektora a čas rieši až LSTM.
* **Prečo je zlepšenie oproti VARX také malé?** Počasie tvorí ≈ 4 % minút meškania; väčšinu nesie
  denný profil a posledné hodnoty, ktoré zachytí aj lineárny model.
* **Ako viete, že rozdiely nie sú náhoda?** Párový blokový bootstrap po dňoch a test Diebolda–Mariana
  na rovnakých hodinách, plus 4 kvartálne foldy a ensemble 3 seedov.
* **Prečo modely podhodnocujú vrcholy?** Cieľ je zošikmený doprava a strata L1/Huber mieri k mediánu.
  Medián chyby je takmer nulový, záporný priemer spôsobuje niekoľko vrcholov 60–110 min.
* **Prečo nepomohlo počasie z okolia (E2)?** Front prejde zo SFO do LAX za ≈ 13 h, teda za náš horizont;
  CNN-LSTM navyše stratí polohu pri sploštení, takže nevie, kde front je.


# Zoznam zdrojov

1. Bureau of Transportation Statistics (2018). *Airline On-Time Performance Data (Reporting Carrier
   On-Time Performance)*. U.S. Department of Transportation. https://www.transtats.bts.gov/
2. Moosavi, S., Samavatian, M. H., Nandi, A., Parthasarathy, S., Ramnath, R. (2019). Short and
   Long-term Pattern Discovery Over Large-Scale Geo-Spatiotemporal Data. In *Proceedings of the 25th
   ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2905–2913.
3. Mantel, N. (1967). The Detection of Disease Clustering and a Generalized Regression Approach.
   *Cancer Research*, 27(2), 209–220.
4. Moran, P. A. P. (1950). Notes on Continuous Stochastic Phenomena. *Biometrika*, 37(1/2), 17–23.
5. Cressie, N., Wikle, C. K. (2011). *Statistics for Spatio-Temporal Data*. Hoboken: Wiley.
6. Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations.
   *The Annals of Statistics*, 17(3), 1217–1241.
7. Diebold, F. X., Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business &
   Economic Statistics*, 13(3), 253–263.
8. Kipf, T. N., Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks.
   In *Proceedings of ICLR 2017*.
9. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014).
   Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.
   In *Proceedings of EMNLP 2014*, 1724–1734.
10. Zhao, L., Song, Y., Zhang, C., Liu, Y., Wang, P., Lin, T., Deng, M., Li, H. (2020). T-GCN:
    A Temporal Graph Convolutional Network for Traffic Prediction. *IEEE Transactions on Intelligent
    Transportation Systems*, 21(9), 3848–3858.
11. Rozemberczki, B. a kol. (2021). PyTorch Geometric Temporal: Spatiotemporal Signal Processing with
    Neural Machine Learning Models. In *Proceedings of the 30th ACM International Conference on
    Information & Knowledge Management (CIKM '21)*, 4564–4573.
12. Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8),
    1735–1780.
13. Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K., Woo, W.-C. (2015). Convolutional LSTM
    Network: A Machine Learning Approach for Precipitation Nowcasting. In *Advances in Neural
    Information Processing Systems 28*, 802–810.
14. Huber, P. J. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical
    Statistics*, 35(1), 73–101.
15. Chollet, F. a kol. *Keras* (verzia 3). https://keras.io
16. Donahue, J., Hendricks, L. A., Guadarrama, S., Rohrbach, M., Venugopalan, S., Saenko, K., Darrell, T.
    (2015). Long-term Recurrent Convolutional Networks for Visual Recognition and Description. In
    *Proceedings of CVPR 2015*, 2625–2634.
17. Prednášky predmetu ACPD, Technická univerzita v Košiciach, akademický rok 2026/2027.
