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
