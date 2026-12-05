# 5 Záver

*Autori kapitoly: osoba B a osoba D. Kapitola nepridáva nové výpočty – spája zistenia analýzy
(kapitoly 1 a 2) s výsledkami modelov (kapitoly 3 a 4). Každé číslo má odkaz na sekciu, odkiaľ pochádza.*

Zadanie kladie dve otázky: **ako počasie ovplyvňuje meškania odletov v priestore a čase** a **ktorý
model – TGCN, ConvLSTM alebo CNN-LSTM – je najpresnejší pri akom počasí**. Odpovedáme na ne v 5.1
a 5.2, v 5.3 uzatvárame hypotézy H1–H8 z analýzy (2.11) pre všetky tri modely.

Ak nie je uvedené inak, čísla modelov sú MAE v minútach z **foldov Q1–Q4** (8 644 okien, celý rok
vrátane snehu), ensemble 3 seedov, s 95 % blokovým bootstrapom po dňoch (3.2). TGCN znamená finálny
variant TGCNSkip s maticou `adj_flights`, ConvLSTM a CNN-LSTM variant E1.

---

## 5.1 Ako počasie ovplyvňuje meškania v priestore a čase

**Z analýzy (kapitoly 1 a 2):**

1. **Počasie zvyšuje meškanie lokálne.** Rovnaké počasie má na rôznych letiskách rôzny účinok
   (interakcia F = 5,5, p ≈ 4·10⁻¹⁰): dážď v SFO +14,5 až +21,3 min, hmla v SEA +13,5 min, hmla v LAX
   a SJC bez účinku, PDX takmer necitlivé (2.2, 2.10).
2. **Počasie pôsobí nepriamo.** Priamy `WeatherDelay` tvorí 1,7 % minút meškania (širší odhad 4,4 %).
   Zníženie kapacity sa účtuje ako NAS (pri daždi v SFO 80 % nadbytku minút), prenos meškajúcich
   lietadiel ako LateAircraft (1.3, 2.9).
3. **V čase sa účinok kumuluje a doznieva.** Po začiatku silného dažďa meškanie rastie 2–4 h a doznieva
   ďalšie 3–4 h, pri hmle a slabom daždi odznie za ≈ 3 h (1.5); korelácia s vlastným počasím je
   najvyššia pri posune 1–4 h, nie pri 0 h (2.5). Sezónnosť meškania počasie nevysvetľuje: najhorší
   mesiac je august takmer bez počasia (12,9 min, 1.4).
4. **Počasie sa presúva v priestore, meškanie po letovej sieti.** Počasie je priestorový proces podľa
   vzdialenosti s dosahom ≈ 500 km (Mantel r = 0,96, panelové Moranovo I s `adj_dist` 0,29); severozápad
   (SEA, PDX) a Kalifornia sú pre počasie oddelené oblasti (2.3, 2.4, 2.7). Zrážky postupujú zo severu
   na juh rýchlosťou ≈ 40–50 km/h (2.6). Meškania sa však hýbu spolu hlavne cez
   **spoločný šok celej siete** (36 % rozptylu anomálií, 2.4) a kde sa šíria, šíria sa **po letoch**,
   nie podľa vzdialenosti: meškajúci prílet sa prenesie do odletu v 63 % prípadov a lietadlo, ktoré
   odlietalo zo SFO s počasím, odletí zo SAN o +30 min neskôr aj pri Jasne v SAN (2.8, 2.10). V hodinovom
   priemere sa tento efekt jednotlivých letov rozriedi (r ≤ 0,07, 2.8).
5. **Priestor a čas sa nedajú oddeliť** (index separability 0,093, CI 0,016–0,148, 2.7).

**Čo k tomu pridali modely (kapitoly 3 a 4):**

* **Lokálnosť sa potvrdila na chybách modelov (H1).** Všetky tri modely aj VARX robia najväčšie chyby
  pri daždi v SFO a LAX a pri hmle v SEA (a tiež pri hmle v SAN, zhodne s 2.2); hmla v LAX a SJC
  a počasie v PDX sú „ľahké“ (5.3).
* **Graf letov pomáha, ale málo** (H2, H3). Graf `adj_flights` zlepší TGCN oproti modelu bez grafu
  (A = I) o 0,06–0,13 min (3.6, 3.8). Pri h = 1 je zlepšenie na hodinu najväčšie pri silnom daždi (−0,23)
  a hmle (−0,14), pri h = 3–6 je preukázateľné už iba za Jasna. Keďže Jasno tvorí ≈ 90 % hodín, väčšina
  celkového prínosu pochádza z neho: graf prenáša najmä spoločný šok siete (bod 4) a krátkodobo aj časť
  účinku počasia; lokálny účinok počasia však model berie hlavne z príznakov samotného letiska.
* **Pohyb počasia v priestore modely nevyužili.** Pomoc LAX a SAN pri daždi v SFO sa nepotvrdila
  (H4, 3.6, 3.8) a počasie z 227 staníc v okolí (E2) nezlepšilo ani jeden mriežkový model (H5, 4.6).
  Pri horizonte do 6 h a okne 24 h model vidí počasie až vtedy, keď dorazí na letisko.
* **Počasie vysvetľuje iba malú časť meškania** (H7). Najlepší model je oproti lineárnemu VARX lepší
  iba o 0,6–0,9 min (≈ 9–14 %); väčšinu predpovede nesie denný profil a posledné hodnoty (4.4).

**Odpoveď na prvú otázku:** počasie meškanie zvyšuje **lokálne a s oneskorením 2–4 h**, a to hlavne
nepriamo cez zníženú kapacitu letiska a meškajúce lietadlá. Ďalej po sieti sa šíri **po letoch, nie
podľa vzdialenosti**. Na celkovom meškaní má počasie malý podiel, ale v jednotlivých hodinách (dážď
v SFO, hmla v SEA) je jeho účinok veľký – a práve tieto hodiny sú pre všetky modely najťažšie.

## 5.2 Ktorý model je najpresnejší pri akom počasí

(obr. 4.2, `results/tables/D/D_porovnanie_pocasie.csv`, `D_rozdiely.csv`; 4.5, 3.8)

*Tabuľka 5.1: MAE (min) podľa počasia v cieľovej hodine, foldy Q1–Q4, h = 1 / 3 / 6.*

| Počasie (hodín) | VARX | TGCN | ConvLSTM | CNN-LSTM | Najlepší |
|---|---|---|---|---|---|
| Jasno (35 752) | 6,47 / 6,99 / 7,47 | **5,57 / 6,35 / 6,74** | 6,04 / 6,65 / 7,05 | 6,18 / 6,53 / 6,92 | TGCN |
| Dážď slabý (2 634) | 7,24 / 7,88 / 8,47 | **6,17 / 7,17 / 7,74** | 6,83 / 7,50 / 7,98 | 6,89 / 7,38 / 7,90 | TGCN |
| Hmla (1 657) | 7,45 / 8,23 / 8,89 | **6,44 / 7,72 / 8,41** | 6,99 / 7,89 / 8,51 | 7,33 / 7,97 / 8,60 | TGCN |
| Dážď stredný/silný (301) | 9,02 / 10,59 / 12,11 | 8,46 / 10,81 / 12,42 | 9,42 / 11,17 / 12,12 | 9,54 / 10,95 / 12,51 | žiadny¹ |
| Sneh (61) | 8,85 / 9,59 / 9,88 | 9,20 / 10,56 / 10,98 | 9,54 / 10,74 / 10,94 | 10,49 / 11,04 / 10,84 | VARX² |

¹ Žiadny neurónový model sa od VARX nelíši pri žiadnom horizonte (všetky intervaly ΔMAE obsahujú 0,
napr. TGCN h = 1: −0,56, CI −1,33; 0,14).
² Neurónové modely majú vyššiu MAE ako VARX (napr. TGCN h = 6: +1,10, CI 0,42; 1,93), lebo tréning
foldu Q1 neobsahuje ani jednu hodinu snehu (3.8). Ide o vlastnosť rozdelenia dát, nie o záver o snehu.

* **TGCN je najpresnejší za Jasna, pri slabom daždi a hmle pri každom horizonte** – teda vo všetkých
  kategóriách, kde je dosť hodín na spoľahlivý záver. Oproti VARX je lepší o 0,5–1,1 min.
* **Mriežkové modely sú druhé:** ConvLSTM pri h = 1 (za Jasna, pri slabom daždi aj hmle), CNN-LSTM
  pri h = 3 a 6 za Jasna a pri slabom daždi (4.4, 4.5).
* **Pri silnom daždi a snehu nevyhráva nijaký neurónový model.** Silný dážď má 301 hodín s vrcholmi
  60–110 min a sneh iba 61 hodín v jedinom folde; intervaly sú široké 2–6 min. Neurónové modely sa
  naučili hlavne „bežné“ hodiny – presne tie, kde je účinok počasia malý (5.1).
* **Na hlavnom teste** (november–december, bez snehu) je poradie rovnaké pri h = 1 (TGCN najlepší vo
  všetkých kategóriách). Pri h = 6 sa modely pri daždi a hmle striedajú (napr. hmla: ConvLSTM 9,09,
  CNN-LSTM 9,25, TGCN 9,28 min), ale pri 113–605 hodinách sú rozdiely v rámci intervalov (3.7, 4.5).

**Odpoveď na druhú otázku:** pre 6 letísk a horizont do 6 h je **najpresnejší TGCN (TGCNSkip
s grafom letov) za Jasna, pri slabom daždi aj hmle**. Pri silnom daždi a snehu je s dátami z roku 2018
najbezpečnejší jednoduchý lineárny VARX – žiadny neurónový model ho tam preukázateľne neprekoná.

## 5.3 Hypotézy H1–H8 – verdikt pre všetky tri modely

Hypotézy sformulovala analýza (2.11). Verdikty pre TGCN sú z 3.6–3.8, pre ConvLSTM z 3.10–3.11, pre
CNN-LSTM zo 4.3–4.7; v tabuľke sú iba najdôležitejšie čísla. „–“ znamená, že sa hypotéza modelu netýka.

*Tabuľka 5.2: Verdikt hypotéz H1–H8 pre všetky tri modely.*

| # | Hypotéza (skrátene) | TGCN | ConvLSTM | CNN-LSTM | Celkovo |
|---|---|---|---|---|---|
| H1 | najťažší dážď v SFO, LAX a hmla v SEA; hmla v LAX/SJC a PDX ľahké | **platí** (SFO dážď 9,1–10,9, SEA hmla 10,6 vs. Jasno 4,8–5,5; hmla v LAX 4,5 = Jasno; navyše ťažká hmla v SAN 8,3 vs. 5,8) | **platí** (SFO dážď 10,4–12,5, SEA hmla 10,8) | **platí** (SFO dážď 9,4–12,1, SEA hmla 11,0) | **platí** |
| H2 | `adj_flights` ≥ `adj_dist`, `adj_chain` | **platí** (h = 1 lepší o −0,07; h = 3–6 rovnaký, nikde horší; iba hlavný test) | – | – | **platí** |
| H3 | graf vs. A = I: malý rozdiel, prínos hlavne pri počasí | **malý rozdiel platí** (−0,06 až −0,13); pri h = 1 je prínos na hodinu najväčší pri silnom daždi (−0,23) a hmle (−0,14), pri h = 3–6 preukázateľný iba za Jasna | – | – | čiastočne |
| H4 | priestor pomôže LAX, SAN pri daždi v SFO, h = 3–6 | **nepotvrdená** (hlavný test: CI obsahujú 0; foldy: LAX s grafom skôr horší +0,24 až +0,26, SAN hranične −0,22 iba pri h = 1) | – | – | nepotvrdená |
| H5 | E2 zlepší LAX, SAN pri h = 6 | – | **nepotvrdená** (náznak iba na foldoch, −0,10) | **nepotvrdená** (E2 horší, +0,05 až +0,31) | nepotvrdená |
| H6 | modely so spojeným priestorom a časom ≥ CNN-LSTM | **platí** (lepší alebo rovnaký všade) | **čiastočne** (lepší iba pri h = 1) | – | čiastočne |
| H7 | zlepšenie oproti VARX malé | **platí** (−0,6 až −0,9) | **platí** (−0,3 až −0,8) | **platí** (−0,3 až −0,9) | **platí** |
| H8 | o snehu sa nedá urobiť záver | **platí** | **platí** | **platí** | **platí** |

Čísla pri H1 sú MAE (min) na foldoch pri h = 1 (`D_letisko_pocasie.csv`), pri H2 ΔMAE na hlavnom
teste (`C_main_tgcnskip_H2_matice.csv`), pri H3 a H4 ΔMAE graf − A = I na foldoch
(`C_folds_tgcnskip_H3_ablacia.csv`, `C_folds_tgcnskip_H4_SFO_dazd.csv`), pri H7 ΔMAE oproti VARX
(min) na hlavnom teste aj foldoch.

**Čo z toho plynie:**

* **Potvrdili sa hypotézy o dátach** (H1, H7, H8): kde je účinok počasia veľký, chybujú všetky modely;
  počasie vysvetľuje málo; o snehu rozhodnúť nevieme. Analýza teda správne odhadla, čo bude ťažké.
* **Nepotvrdili sa hypotézy o priestorovom prenose počasia** (H4, H5): ani graf, ani počasie z okolia
  nepomohli letiskám na juhu pri daždi na severe. Advekcia (2.6) je zreteľná v dátach počasia, ale pri
  horizonte do 6 h ju modely nevyužijú – front zo SFO do LAX ide ≈ 13 h.
* **Hypotézy o architektúre platia iba sčasti** (H2 platí, H3 a H6 čiastočne): graf letov je správna
  voľba (H2), ale jeho prínos je malý a nesie hlavne spoločný šok siete; pri počasí pomôže iba na
  najkratší horizont (H3). Spojenie priestoru a času v jednej bunke (H6) samo nestačí – ConvLSTM je pri h = 3–6 horší ako CNN-LSTM, a štandardný TGCN bez skip
  cesty bol pri h = 1 horší ako oba mriežkové modely (3.12). Rozhoduje, či model vie **oddeliť vlastný
  signál letiska od susedov**.

## 5.4 Porovnanie troch modelov v skratke

*Tabuľka 5.3: Porovnanie troch modelov v skratke.*

| | TGCN (TGCNSkip) | ConvLSTM | CNN-LSTM |
|---|---|---|---|
| priestor | graf 6 letísk, hrany = počet letov | mriežka 17 × 9, konvolúcia v bránach LSTM | mriežka 17 × 9, CNN na každú hodinu, potom sploštenie |
| čas | GRU, priestor v každom kroku | LSTM so stavom ako mapa | LSTM nad vektorom hodiny |
| parametre | 12 635 | 381 155 | 92 178 |
| MAE foldy h = 1 / 3 / 6 | **5,67 / 6,50 / 6,92** | 6,16 / 6,80 / 7,22 | 6,30 / 6,68 / 7,10 |
| silná stránka | všetky bežné kategórie počasia, malý a stabilný | krátky horizont (h = 1) z mriežkových | h = 3–6 z mriežkových, rýchly tréning |
| slabá stránka | nevidí počasie mimo letísk | veľa parametrov, rýchle preučenie, vyhladzuje | stratí polohu pri sploštení, E2 nevyužije |

**Prečo vyhral graf:** úloha má 6 cieľových bodov a meškanie sa šíri po letoch (2.8). Graf `flights`
zodpovedá presne tejto štruktúre, kým mriežka má 153 buniek, z ktorých iba 6 sú letiská. Všetky tri
modely však majú spoločné obmedzenia: **podhodnocujú vrcholy meškania** (priemer chyby −3 až −4 min na
hlavnom teste) a pri silnom daždi a snehu nie sú lepšie ako VARX. Podhodnocovanie neodstráni ani
výmena straty (Huber vs. L1), ani nižší learning rate; príčinou je tvar cieľa: meškanie je silne šikmé
a strata typu L1/Huber mieri k mediánu (3.7, 4.7).

## 5.5 Obmedzenia práce

* **Jeden rok letov (2018)** a ten bol suchší ako priemer (−12 % udalostí, 1.6). Silný dážď má 301
  hodín, sneh 61 hodín na 2 letiskách – na spoľahlivé závery o extrémnom počasí to nestačí.
* **Iba 6 letísk:** priestorovej informácie je málo, štatistické testy na grafe majú malú silu (2.12).
* **Kategórie počasia sú z jednej stanice na letisku;** chýbajúci záznam sa javí ako Jasno (1.9).
* **Foldy nie sú úplne nezávislé od výberu modelov:** ladenie prebehlo na validácii hlavného
  rozdelenia (september–október), ktorá leží v testoch Q3 a Q4, a Q4 sa prekrýva s hlavným testom (4.9).
  V každom folde tréning obsahuje aj neskoršie mesiace (1.7).
* **Časy tréningu sú z rôzneho hardvéru** (CPU, GPU T4, notebookové GPU), teda iba orientačné.
* **Dĺžka okna L = 24 h sa netestovala,** aby všetky modely mali rovnaké testovacie okná (4.9).
* Diebold–Mariano na foldoch spája časové rady cez hranice štvrťrokov (zanedbateľný počet párov, 3.12).

## 5.6 Čo by sa dalo zlepšiť

* **Viac rokov letov** – hlavne kvôli snehu a silnému dažďu, kde sú dnes intervaly široké 2–6 min.
* **Predpoveď počasia namiesto pozorovaného počasia** na vstupe. Modely dnes vidia počasie až keď
  nastane; variant „oracle“ s počasím v čase T + h (pripravený v `WindowDataset`) by ukázal, koľko
  by pomohla dobrá predpoveď.
* **Orientovaný alebo časovo premenný graf** (`adj_flights_directed`, počet letov v danej hodine), ktorý
  by zachytil smer šírenia (sever → juh, 2.6) – dnešná symetrická matica smer nevidí (3.9).
* **Strata zameraná na vrcholy** (kvantilová strata pre horné kvantily, MSE) a hodnotenie chyby nad
  prahom, ak je cieľom zachytiť veľké meškania – za cenu horšej MAE (4.7).
* **Mriežka, ktorá zachová polohu letísk** – napr. výber buniek letísk pred sploštením alebo pozornosť
  (attention) na bunky, aby mohol model využiť počasie z okolia (E2) cielene (4.6, 4.8).
