# Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM

*Predikcia hodinového meškania odletov na 6 letiskách západného pobrežia USA (2018)*

# Úvod

*Autor: osoba A (zostavenie správy).*

Meškanie letov sa šíri v priestore aj v čase. Lietadlo, ktoré mešká v jednom meste, odletí neskôr aj
z ďalšieho. Zlé počasie na jednom letisku zníži jeho kapacitu na hodiny a front, ktorý sa presúva
pozdĺž pobrežia, zasiahne postupne niekoľko letísk. Predikcia meškania je preto prirodzená
**priestorovo-časová úloha**: model musí spojiť históriu letiska s tým, čo sa deje na ostatných
letiskách a v okolitom počasí.

**Zadanie.** Predikujeme priemerné hodinové meškanie odletov na šiestich letiskách západného pobrežia
USA – SEA, PDX, SFO, SJC, LAX a SAN (zo severu na juh) – v roku 2018, na horizontoch 1, 3 a 6 hodín
dopredu. Porovnávame tri neurónové modely, ktoré spracúvajú priestor a čas rôzne:

* **TGCN** – grafová konvolúcia nad grafom letísk vnútri rekurentnej bunky GRU,
* **ConvLSTM** – konvolúcia na mriežke regiónu vnútri bunky LSTM,
* **CNN-LSTM** – najskôr konvolúcia na každú hodinovú mapu, potom LSTM nad ich súhrnom.

Odpovedáme na dve otázky zo zadania:

1. **Ako počasie ovplyvňuje meškania odletov v priestore a čase?**
2. **Ktorý model je najpresnejší pri akom počasí?**

**Dáta.** Lety pochádzajú z databázy BTS On-Time Performance [2] (1 323 693 letov cez 6 letísk,
745 226 odletov), udalosti počasia z datasetu Moosavi a kol. [17]: stanice na letiskách a 227 staníc
regiónu, roky 2016–2022. Oba zdroje sa prekrývajú iba v roku 2018 (8 760 hodín). Z dát sme zostavili
spoločný dátový kontrakt: príznaky letísk [8 760 × 6 × 22], cieľ, masku platných hodín a kategóriu
počasia (Jasno, dážď slabý, dážď stredný/silný, hmla, sneh). Pre mriežkové modely je ten istý vstup
prevedený na mapu 17 × 9 buniek; variant E2 navyše obsahuje počasie zo všetkých staníc regiónu.

**Postup.** Všetky modely dostanú rovnaké vstupné okná (24 h), rovnaké rozdelenia dát a rovnakú
normalizáciu. Hyperparametre každého modelu sa ladia s rovnakým rozpočtom (12 konfigurácií, výber
podľa validácie) a každý model sa trénuje s 3 seedmi. Hodnotíme na hlavnom teste (november–december)
a na štyroch štvrťročných foldoch, ktoré spolu pokryjú celý rok vrátane snehu. Rozdiely modelov
overujeme párovým blokovým bootstrapom [14] a testom Diebolda a Mariana [7]. Referenciou sú baseline
modely, hlavne lineárny VARX.

**Hlavné výsledky v skratke.**

* Počasie zvyšuje meškanie **lokálne a s oneskorením 2–4 h**, hlavne nepriamo cez zníženú kapacitu
  letiska a meškajúce lietadlá. Meškania letísk sa hýbu spolu hlavne cez spoločný šok celej siete
  a kde sa šíria, šíria sa po letoch, nie podľa vzdialenosti (kapitoly 1, 2 a 5.1).
* Najpresnejší je **TGCN s grafom letov** a našou úpravou TGCNSkip. Na foldoch dosahuje MAE 5,67 / 6,50 /
  6,92 min pri h = 1 / 3 / 6, ConvLSTM 6,16 / 6,80 / 7,22, CNN-LSTM 6,30 / 6,68 / 7,10 a lineárny VARX
  6,59 / 7,13 / 7,63 min. TGCN vyhráva za Jasna, pri slabom daždi aj v hmle. Pri silnom daždi a snehu
  nie je od VARX preukázateľne lepší žiadny neurónový model (kapitola 5.2).
* Zlepšenie oproti VARX je malé (≈ 4–14 %), lebo počasie vysvetľuje iba ≈ 4 % minút meškania.
  Počasie z okolitých staníc (variant E2) nepomohlo ani jednému mriežkovému modelu (kapitoly 4.6, 5.3).

**Štruktúra správy.**

| Kapitola | Obsah | Autor |
|---|---|---|
| 1 Dáta a časová analýza | zdroje, spracovanie, dátový kontrakt, časové vlastnosti, vplyv počasia v čase, baseline modely | osoba A |
| 2 Priestorová a priestorovo-časová analýza | matice susednosti, priestorová autokorelácia, šírenie počasia a meškaní, hypotézy H1–H8 | osoba B |
| 3 Formulácia problému, TGCN a ConvLSTM | predikčná úloha, spoločné hodnotenie, TGCN, TGCNSkip, ConvLSTM, porovnanie grafu a mriežky | osoba C |
| 4 CNN-LSTM a porovnanie všetkých modelov | mriežka E1/E2, CNN-LSTM, porovnanie troch modelov, podhodnocovanie meškania | osoba D |
| 5 Záver | odpovede na otázky zadania, verdikt hypotéz H1–H8, obmedzenia | osoby B a D |

Obrázky a tabuľky sú číslované v rámci kapitol (obr. 3.2, tab. 4.6). Čísla v hranatých zátvorkách
odkazujú na zoznam zdrojov na konci správy. Ak nie je uvedené inak, chyby sú MAE v minútach a intervaly
sú 95 % intervaly blokového bootstrapu po dňoch. Desatinná čiarka platí v texte aj v tabuľkách, súbory
v `results/` používajú bodku.

**Reprodukovateľnosť.** Celý kód, spracované dáta, predikcie všetkých modelov, tabuľky a obrázky sú
v repozitári projektu. Každá kapitola končí príkazmi, ktoré jej výsledky vytvoria. Poradie krokov celého
pipeline je v README; z čistého klonu repozitára (so surovými dátami v `data/raw/`) sa všetky tabuľky
a obrázky analýzy aj hodnotenia vytvoria za ≈ 5 minút a zhodujú sa s verziou v repozitári.


# 1 Dáta a časová analýza

*Autor kapitoly: osoba A. Kód: `src/data/`, `src/analysis/temporal/`, `src/baselines/`. Všetky čísla
sú reprodukovateľné príkazmi v časti 1.8; tabuľky sú v `results/tables/A/`, obrázky v `results/figures/A/`.*

Cieľom kapitoly je opísať, aké dáta máme, ako sme ich spracovali do spoločného formátu pre všetky tri
modely, aké časové vlastnosti má meškanie odletov a ako sa v čase prejavuje počasie. Každé zistenie je
uvedené číslom, odkazom na graf alebo tabuľku a vetou o tom, čo z neho plynie pre modelovanie.

---

## 1.1 Zdroje dát a rozsah

*Tabuľka 1.1: Zdrojové dáta a ich rozsah po filtri na 6 letísk.*

| Dataset | Rozsah | Po filtri na náš problém |
|---|---|---|
| `WeatherEvents_Jan2016-Dec2022.csv` | 8 627 181 udalostí počasia, celé USA, 2016–2022, čas v UTC | 16 761 udalostí na 6 letiskách (2 143 v roku 2018); 803 177 udalostí z 227 staníc v mriežke regiónu |
| `2018_flights_on_time.csv` | 7 206 195 letov (BTS On-Time), 1. 1.–31. 12. 2018, 109 stĺpcov, čas miestny | 1 323 693 letov so štartom alebo cieľom na 6 letiskách; 745 226 odletov; 166 789 letov priamo medzi nimi |
| `airports_lookup.csv` | súradnice letísk (IATA) | 6 letísk SEA, PDX, SFO, SJC, LAX, SAN |

Lety pochádzajú z databázy BTS Airline On-Time Performance [2], udalosti počasia (záznamy meteostaníc,
ktoré pokrývajú celé USA) z datasetu Moosavi a kol. [17].

Jediný rok, ktorý pokrývajú oba datasety, je **2018**. Na ňom beží celá analýza meškaní, cieľ aj
modely. Počasie z rokov 2016–2022 slúži iba ako kontext na posúdenie, či bol rok 2018 typický (1.6).

Uzly sú v pevnom poradí `[SEA, PDX, SFO, SJC, LAX, SAN]`, teda zo severu na juh. Každé letisko má
vlastnú meteostanicu (KSEA … KSAN) vzdialenú od súradníc letiska najviac 2,0 km
(`A4_letisko_stanica.csv`), takže spojenie letisko ↔ stanica je jednoznačné.

## 1.2 Spracovanie dát (dátový kontrakt)

**Lety** (`src/data/clean_flights.py`):

* Filter na lety, ktoré štartujú alebo pristávajú na jednom zo 6 letísk. Pre B (šírenie meškaní) sa
  uložia všetky do `data/interim/flights_clean.parquet`.
* Plánovaný čas odletu `FlightDate + CRSDepTime` (HHMM, US/Pacific) prepočítame na UTC s ohľadom na
  letný čas. Prílety sa prepočítavajú podľa `CRSArrTime` v čase cieľa. Dátum príletu (rovnaký alebo
  nasledujúci deň) sa určí ako kandidát najbližší k `odlet + CRSElapsedTime`, čo sa týka 27 875 letov
  cez polnoc.
* Zrušené lety (0,90 % odletov) sa do priemeru meškania nepočítajú, ich podiel v hodine je samostatný
  príznak. Odklonené lety (0,25 %) odleteli, takže ich `DepDelay` sa počíta.
* Extrémy: `DepDelay` sa pred priemerovaním oreže na interval [−60, 360] min. Týka sa to 934 letov
  (0,13 %) s maximom 1 527 min. Jeden takýto let by inak posunul priemer celej hodiny o desiatky minút.

**Počasie** (`src/data/weather_hourly.py`):

* Udalosť je aktívna v hodine [h, h+1), ak sa s ňou interval `[StartTime, EndTime)` prekrýva.
  Zrážky udalosti sa do hodín rozdelia úmerne prekryvu.
* Na hodinu a letisko vzniknú tieto príznaky: one-hot typy, maximálna závažnosť (Light/UNK = 1,
  Moderate = 2, Heavy/Severe = 3), zrážky, aktívny podiel hodiny a počet hodín od poslednej udalosti.
  Počasie sa načítava od 30. 12. 2017 kvôli vstupnému oknu.
* **Kategórie na hodnotenie:** 0 Jasno, 1 Dážď slabý, 2 Dážď stredný/silný, 3 Hmla, 4 Sneh. Pri
  prekryve platí priorita Sneh > Hmla > Dážď silný > Dážď slabý. Rozhodnutia o nejednoznačných
  prípadoch:
  * `Precipitation` (závažnosť UNK, 12 hodín v roku 2018) patrí k slabému dažďu.
  * `Cold` (14 hodín) patrí k Jasnu, pretože nejde o zrážky ani zníženú viditeľnosť.
  * `Storm` a `Hail` by patrili k silnému dažďu, v roku 2018 sa však na našich letiskách nevyskytujú.
  * Kategória „Dážď stredný/silný“ zahŕňa `Moderate` aj `Heavy`, preto má 301 platných hodín a nie
    194 ako v predbežnom výpočte, ktorý bral iba `Heavy`.
  * Kategórie sa prekrývajú iba v 32 z 5 898 hodín s udalosťou, takže na poradí priority prakticky
    nezáleží.
* Pre mriežku osoby D sa ukladá aj riedka hodinová tabuľka všetkých **227 staníc** v obdĺžniku
  32–49° N × 125–116° W (`weather_region_hourly.parquet`). Pôvodný odhad bol 222 staníc. Rozdiel nie je
  spôsobený hranicami obdĺžnika: aj pri polootvorených intervaloch vychádza 227. Všetkých 6 letísk
  padne do rôznych buniek (`grid_index.json`).

**Cieľ a maska** (`src/data/build_processed.py`):

* Cieľ *y* je priemerný orezaný `DepDelay` odletov z letiska, ktorých plánovaný odlet padne do danej
  hodiny UTC. Časová os je 1. 1. 2018 00:00 až 31. 12. 2018 23:00 UTC, spolu 8 760 hodín.
* Hodina je platná (mask = 1), ak má aspoň 3 uskutočnené odlety. Platných je 77,9 % hodín, od 68,5 %
  v SJC po 83,3 % v SEA. Neplatné sú hlavne nočné hodiny: medzi 1:00 a 4:59 miestneho času odletí za
  celý rok 966 lietadiel.
* Lety z večera 31. 12. miestneho času patria v UTC do roku 2019 (538 odletov), preto vypadnú.
  Začiatok 1. 1. UTC zase zodpovedá večeru 31. 12. 2017, z ktorého lety nemáme.

*Tabuľka 1.2: Súbory dátového kontraktu v `data/processed/`.*

| Súbor | Tvar | Obsah |
|---|---|---|
| `X_nodes.npy` | [8760, 6, 22] | príznaky uzlov (nenormalizované, zoznam vo `feature_names.json`): 5 × one-hot kategórie, závažnosť, zrážky, aktívny podiel hodiny, hodiny od poslednej udalosti, plánované odlety, *y* z minulosti, príznak platnosti, podiel > 15 min, podiel zrušených, počet a priemerné meškanie príletov, hodina, deň v týždni a deň v roku (sin/cos) |
| `Y.npy`, `mask.npy` | [8760, 6] | cieľ v minútach (0, kde mask = 0) a maska |
| `weather_cat.npy` | [8760, 6] | kategória 0–4 |
| `timestamps.csv` | 8 760 riadkov | čas UTC aj miestny a príslušnosť každej hodiny k časti každého rozdelenia |
| `split.json`, `scaler.json` | – | rozdelenia (1.7) a μ, σ iba z tréningovej časti každého rozdelenia |
| `grid_index.json` | 6 × (riadok, stĺpec) | bunky letísk v mriežke 17 × 9 |

Trieda `WindowDataset(mode="graph"|"grid", L=24, H=(1, 3, 6), split, part)` z
`src/data/window_dataset.py` vytvára okná a normalizuje. Platné vzorky (t0 = posledná vstupná hodina)
sú iba tie, ktorých všetky hodiny od t0 − L + 1 po t0 + 6 ležia v jednej časti rozdelenia. Trieda
funguje priamo ako PyTorch `Dataset` a pre Keras má metódu `as_arrays()`.

**Kontroly spojenia** (`A4_kontroly_spojenia.csv`, `A4_letny_cas_okolie.csv`):

* Hodnota `CRSDepTime = "2400"` sa nevyskytuje ani raz. Všetky časy majú 4 znaky, preto sa musia
  načítať ako text.
* **Letný čas:** 11. 3. medzi 02:00 a 02:59 neodlieta nič. Dňa 4. 11. padne do dvojznačnej hodiny
  01:00–01:59 iba 5 odletov, ktoré priraďujeme k letnému času. Počty odletov po hodinách UTC okolo
  oboch zmien nemajú dieru ani zdvojenie, lebo zmena času padne do nočnej pauzy. Spojenie s počasím
  v UTC preto letný čas prakticky neovplyvní.
* Stĺpce s príčinami meškania sú vyplnené presne pri letoch s `ArrDelay ≥ 15` (zhoda 100 %). Chýbajúce
  hodnoty sú teda vlastnosť datasetu, nie chyba (`A1_chybajuce_hodnoty.csv`). Chýbajúce `DepDelay`
  (6 484) a `Tail_Number` (664) sú výlučne pri zrušených letoch.

## 1.3 Obsah a charakteristiky

**Rozdelenie meškania je silne šikmé** (obr. 1.1, `A1_depdelay_statistiky.csv`).

*Tabuľka 1.3: Opisné štatistiky meškania odletov `DepDelay` v roku 2018.*

| Štatistika | Hodnota |
|---|---|
| medián / priemer `DepDelay` | −2 / 8,1 min |
| 99. percentil | 157 min |
| šikmosť / excess špicatosť | 9,8 / 192 |
| lety s odletom včas alebo skôr | 60,3 % |
| lety meškajúce > 15 min | 16,9 % |
| lety meškajúce > 60 min | 5,2 % |

Lety meškajúce viac ako 60 min (5,2 %) tvoria **57 % všetkých minút meškania**. Priemer je preto
ťahaný chvostom, a preto *y* orezávame a vedľa MAE uvádzame aj RMSE, ktoré chvost penalizuje viac.

![Obrázok 1.1](../results/figures/A/A1_depdelay_rozdelenie.png)

*Obrázok 1.1: Rozdelenie meškania odletov `DepDelay` v roku 2018 (6 letísk).*

**Letiská sa líšia úrovňou aj šumom** (`A1_depdelay_po_letiskach.csv`, `A1_hodinovy_ciel.csv`).
SFO má najvyššie priemerné meškanie (10,9 min, 20,6 % letov > 15 min), PDX najnižšie (4,4 min). Medián
počtu odletov v platnej hodine je 31 v LAX, ale iba 9 v PDX a SJC. Hodinový cieľ malých letísk je
preto priemerom z menšieho počtu letov a je zašumenejší. *Pre modely:* chyba sa bude medzi letiskami
líšiť aj bez vplyvu počasia, preto ju hodnotíme po letiskách.

**Hodinový cieľ** má priemer 7,3 min, medián 4,2 min, smerodajnú odchýlku 12,5 min a šikmosť 2,7
(obr. 1.2). Priemerovaním v rámci hodiny sa šikmosť znížila z 9,8 na 2,7, no cieľ je
stále výrazne nesymetrický.

![Obrázok 1.2](../results/figures/A/A1_hodinovy_ciel.png)

*Obrázok 1.2: Rozdelenie hodinového cieľa *y* – priemerného meškania odletov v hodine.*

**Zrušené lety** (obr. 1.3): 0,90 % odletov, najviac v SFO (1,37 %). Tretina zrušení
(33,7 %) má ako príčinu počasie. V SFO je to 907 z 2 409 zrušení, čo je jasný signál, že dážď a hmla
v SFO zasahujú do prevádzky.

![Obrázok 1.3](../results/figures/A/A1_zrusene_lety.png)

*Obrázok 1.3: Zrušené odlety v roku 2018.*

**Počasie spôsobuje meškanie hlavne nepriamo** (obr. 1.4). Z minút meškania
pripadá na príčiny:

*Tabuľka 1.4: Podiel minút meškania podľa príčiny (štatistika BTS).*

| Príčina | Podiel minút |
|---|---|
| meškajúce lietadlo z predchádzajúceho letu (`LateAircraftDelay`) | 41,3 % |
| dopravca (`CarrierDelay`) | 30,8 % |
| NAS, teda riadenie letovej prevádzky (`NASDelay`) | 26,0 % |
| počasie priamo (`WeatherDelay`) | 1,7 % |

Priamy podiel počasia je od 0,8 % (SJC) po 3,8 % (SEA). Zlé počasie sa v štatistike BTS zapisuje
prevažne ako NAS (obmedzená kapacita dráh) a následne ako meškajúce lietadlo. *Pre modely:* priamy
`WeatherDelay` by vplyv počasia výrazne podcenil. Užitočné sú príznaky prenosu, napríklad meškanie
príletov, ktoré je v `X_nodes` zahrnuté, a graf letov medzi letiskami, ktorý pripravuje B.

![Obrázok 1.4](../results/figures/A/A1_priciny_meskania.png)

*Obrázok 1.4: Príčiny meškania podľa štatistiky BTS (podiel minút meškania).*

**Udalosti počasia** (obr. 1.5, `A1_trvanie_udalosti.csv`): medián trvania je
1,0 h a 90. percentil 4 h. Krok 1 hodina teda zodpovedá dĺžke typickej udalosti. V roku 2018 je
v platných hodinách 36 205 hodín Jasna, 2 660 slabého dažďa, 301 stredného/silného dažďa, 1 698 hmly a
61 snehu (`A1_hodiny_kategorii_2018.csv`). Sneh sa vyskytuje iba v SEA a PDX a takmer výlučne vo
februári. Hmla dominuje v LAX (581 platných hodín, viac ako dážď), dážď v SEA a PDX.

![Obrázok 1.5](../results/figures/A/A1_udalosti_pocasia.png)

*Obrázok 1.5: Vľavo trvanie udalostí počasia na 6 letiskách (2016–2022), vpravo podiel platných hodín s počasím podľa letiska (2018).*

## 1.4 Časové vlastnosti

**Denný profil** (obr. 1.6, vľavo hore): meškanie počas dňa narastá z −1,3 min o 5:00
miestneho času na maximum 11,9 min o 13:00 a vysoké ostáva až do večera. Ráno lietadlá štartujú
„čisté“, počas dňa sa meškanie prenáša z letu na let, čo zodpovedá 41 % podielu meškajúceho
lietadla. *Pre modely:* hodina dňa je najsilnejší deterministický prediktor, preto je v príznakoch
ako sin/cos a hodnotiť by sa mala aj anomália voči dennému profilu.

**Týždenný profil:** najhoršie sú piatok (10,5 min) a štvrtok (9,6 min), najlepšia sobota (5,8 min).
Rozdiel cez týždeň (4,7 min) je porovnateľný s efektom slabého dažďa.

**Ročný profil 2018** (`A2_mesacny_profil.csv`): priemer klesá od 12,9 min v auguste po 4,8 min
v septembri. Najhorší mesiac (august) je zároveň takmer bez počasia na našich letiskách
(obr. 1.6, vpravo dole). Letné meškanie má teda iný pôvod než miestne počasie: vyťaženosť
siete a prenos z iných častí USA. Mesiace s najviac počasím (január, marec, november) nemajú
najvyššie meškanie. *Pre modely:* sezónny priemer meškania sa nedá vysvetliť miestnym počasím, takže
modely sa ho nemôžu naučiť iba z príznakov počasia. Pri porovnaní po kategóriách je preto dôležitá aj
anomália voči sezónnemu profilu.

![Obrázok 1.6](../results/figures/A/A2_profily.png)

*Obrázok 1.6: Denný, týždenný a ročný profil meškania odletov a počasia (2018).*

**Denné rady** (obr. 1.7, `A2_najhorsie_dni.csv`): najhoršie dni sú epizodické a väčšinou
sprevádzané počasím. SEA 20. 11. 2018 mala priemer 126,7 min pri 13 hodinách počasia a SFO 6. 4.
56,9 min pri 23 hodinách počasia. SFO 14. 8. (43,1 min) však bola bez počasia, čo potvrdzuje, že
nie všetky extrémy vysvetlí počasie.

![Obrázok 1.7](../results/figures/A/A2_denne_rady.png)

*Obrázok 1.7: Denný priemer meškania odletov po letiskách v roku 2018.*

**Autokorelácia** (obr. 1.8, `A2_acf_stacionarita.csv`):

* ACF hodinového *y* pri posune 1 h je v priemere 0,45, od 0,18 v PDX po 0,71 v SFO. Pri malých
  letiskách prevláda šum z malého počtu letov.
* Výrazné vrcholy pri 24 h a 48 h (0,17–0,32) predstavujú dennú periodicitu.
* Po odčítaní profilu hodina × deň v týždni zostáva ACF anomálie 0,42 pri 1 h a 0,23 pri 6 h. Meškanie
  má teda aj krátkodobú pamäť nad rámec sezónnosti, ktorá odznie približne za pol dňa.
* PACF má významné posuny 1 (0,45) a 2 (0,23), potom je takmer nulová, s malým záporným vrcholom pri
  25–26 h. Hodinová rada sa teda správa približne ako AR(2) so sezónnou zložkou.
* ACF denného priemeru má lokálne maximum pri 7 dňoch (0,17–0,32), čo je týždenná periodicita.

*Pre modely:* okno L = 24 h pokryje krátku pamäť aj jeden denný cyklus. Horizonty 1, 3 a 6 h ležia
v oblasti, kde krátka pamäť ešte existuje (ACF anomálie 0,42 → 0,23), takže prínos histórie by mal
s horizontom klesať.

![Obrázok 1.8](../results/figures/A/A2_acf_pacf.png)

*Obrázok 1.8: Autokorelačná (ACF) a parciálna autokorelačná funkcia (PACF) hodinového cieľa.*

**Stacionarita** dennej rady: ADF [6] zamieta jednotkový koreň na všetkých letiskách (p ≤ 0,021). KPSS [15]
nezamieta stacionaritu okrem SEA (p = 0,01) a hraničného PDX (p = 0,07). Rada je stacionárna okolo
sezónneho profilu, bez trendu. Výnimkou je SEA, ktorú ovplyvňujú novembrové extrémy. Normalizácia
μ, σ z tréningu je preto oprávnená, ale test (november–december) má o niečo inú úroveň než tréning
(priemer *y* 7,8 vs. 7,6 min).

## 1.5 Vplyv počasia v čase

**Meškanie podľa kategórie počasia** (obr. 1.9, `A3_meskanie_podla_kategorie.csv`;
anomália = *y* mínus priemer letisko × hodina × deň v týždni):

*Tabuľka 1.5: Meškanie podľa kategórie počasia v platných letisko-hodinách 2018 (min).*

| Kategória | Platných hodín | Priemer *y* (95 % CI) | Medián | Anomália |
|---|---|---|---|---|
| Jasno | 36 205 | 7,0 (6,9–7,1) | 4,1 | −0,4 |
| Dážď slabý | 2 660 | 8,0 (7,5–8,5) | 3,9 | +1,8 |
| Hmla | 1 698 | 10,2 (9,4–11,1) | 5,6 | +3,5 |
| Sneh | 61 | 12,2 (9,2–15,3) | 10,3 | +6,0 |
| Dážď stredný/silný | 301 | 15,9 (13,6–18,4) | 10,3 | +9,1 |

Poradie od Jasna po silný dážď platí aj pre anomáliu, takže nejde iba o to, že počasie prichádza
v rušnejších hodinách. Interval pre sneh je pri 61 hodinách široký (±3 min), a preto závery o snehu
treba formulovať opatrne.

![Obrázok 1.9](../results/figures/A/A3_pocasie_vs_meskanie.png)

*Obrázok 1.9: Meškanie podľa kategórie počasia: celkovo (vľavo), anomália po letiskách (v strede) a podľa sezóny a dennej doby (vpravo).*

**Účinok počasia je silne lokálny** (obr. 1.9, stredný panel):

* SFO: dážď stredný/silný +20,4 min (68 h), dážď slabý +13,7 min. Priemer pri akomkoľvek daždi je
  26,3 min oproti 9,1 min za jasna. Dôvodom sú paralelné dráhy SFO, ktoré pri zlom počasí znižujú
  kapacitu.
* SEA: hmla +12,9 min (244 h), priemer 17,6 vs. 5,2 min za jasna.
* LAX: hmla +0,3 min pri 581 hodinách (7,5 vs. 7,4 min), teda bez účinku. Hmla v LAX je bežná
  a prevádzka je na ňu pripravená. Rovnako SJC: hmla +0,3 min.
* PDX: počasie takmer nemá vplyv (slabý dážď −0,1 min, hmla +2,6 min).

*Pre modely:* rovnaký typ počasia má na rôznych letiskách úplne iný účinok. Model preto potrebuje
príznaky počasia na úrovni uzla a parametre, ktoré sa môžu líšiť medzi letiskami. Najťažšie
predikovateľné kombinácie sú dážď v SFO a hmla v SEA (hypotézy pre C a D).

**Sezóna a denná doba** (obr. 1.9, pravý panel, `A3_kategoria_x_doba_x_sezona.csv`):

* Silný dážď má na jar a na jeseň dopoludnia a večer anomáliu +14 až +20 min. V zime je jeho účinok
  oveľa menší (+2 až +11 min), hoci zimného dažďa je najviac. Neočakávaný dážď mimo zimy teda
  narušuje prevádzku viac.
* Hmla je najčastejšia na jeseň ráno (277 h), no tam má iba +4,6 min. Najväčší účinok má večer
  (v lete +10,8 min pri 63 h), keď narazí na už nahromadené meškanie.

*Pre modely:* účinok počasia závisí od sezóny a dennej doby, preto sú príznaky času a počasia vo
vstupe spolu a nelineárny model ich môže kombinovať.

**Nábeh a doznievanie** (obr. 1.10, `A3_event_study.csv`). Epizóda počasia je súvislý úsek
hodín s udalosťou; medzery do 1 h sa spájajú. Anomália sa počíta voči začiatku a koncu epizódy:

* Pri silnom daždi anomália po začiatku narastá postupne: +2,8 min po 1 h, +5,8 po 2 h, +8,3 po 4 h.
  Meškanie sa teda kumuluje s oneskorením.
* Pri konci epizódy silného dažďa je anomália ešte +4,5 min a interval spoľahlivosti obsahuje nulu až
  približne 4 h po konci. Pri hmle (+3,3 min pri konci) a slabom daždi (+1,6 min) meškanie odznie
  približne za 3 h.
* Snehových epizód s platnými hodinami je iba 13, takže pre sneh tento odhad nie je spoľahlivý.

![Obrázok 1.10](../results/figures/A/A3_event_study.png)

*Obrázok 1.10: Anomália meškania okolo začiatku a konca epizódy počasia.*

**Korelácia s posunom** (obr. 1.11): korelácia počasia v čase *t* s anomáliou
v čase *t + k* je na SEA a SFO vyššia pri *k* = 3 h ako pri *k* = 0 (SEA 0,131 vs. 0,104; SFO 0,229
vs. 0,214). Na PDX a SJC je pri všetkých posunoch pod 0,06.

![Obrázok 1.11](../results/figures/A/A3_korelacia_s_posunom.png)

*Obrázok 1.11: Korelácia počasia v čase *t* s anomáliou meškania v čase *t + k*.*

*Pre modely:* **počasie pozorované do času T obsahuje informáciu o meškaní v T+1 až T+3 h**, pretože
účinok sa kumuluje a doznieva 3–4 h. Predikcia iba z minulého počasia (bez „oracle“ počasia v T+h)
má preto zmysel. Pre h = 6 h však bude signál počasia slabší.

## 1.6 Je rok 2018 typický?

(obr. 1.12, `A4_udalosti_po_rokoch.csv`, `A4_typickost_2018_mesiace.csv`)

* Rok 2018 mal na 6 letiskách **2 143 udalostí počasia, o 12 % menej** ako priemer ostatných rokov
  (2 436).
* Pre SEA a PDX bol 2018 najsuchší zo všetkých 7 rokov (poradie 7/7). SJC bola mierne nad priemerom
  (1,13 × priemer).
* Sezónny tvar je v 2018 rovnaký ako v ostatných rokoch: január má za 7 rokov 2 530 udalostí, júl 318.
  Z 72 mesačných hodnôt (6 letísk × 12 mesiacov) má iba 6 odchýlku |z| > 2:
  * menej udalostí: SEA február (42 vs. 81) a máj (11 vs. 41),
  * viac udalostí: SJC november (57 vs. 25, z = 4,7), SFO november (49 vs. 24), LAX október (40 vs. 20).

*Pre modely:* rok 2018 je typický tvarom sezóny, no na severe je chudobnejší na udalosti.
**Testovací november bol v Bay Area mimoriadne daždivý**, takže hlavný test obsahuje veľa dažďa
(618 h slabého a 113 h silného), čo je pre porovnanie modelov výhodné. Zistenia o daždi v SFO a SJC
sú však založené na nadpriemerne daždivom testovacom období.

![Obrázok 1.12](../results/figures/A/A4_typickost_2018.png)

*Obrázok 1.12: Udalosti počasia v roku 2018 v porovnaní s rokmi 2016–2022.*

## 1.7 Rozdelenie dát a počasie v ňom

(`A4_kategorie_v_rozdeleniach.csv`, `A4_rozdelenia_datumy.csv`)

Medzi časťami je **medzera 30 h** (L + max H), aby sa okná neprekrývali. Medzera sa odreže z tréningu
alebo validácie, nikdy z testu.

*Tabuľka 1.6: Hlavné rozdelenie dát.*

| Časť | Obdobie (UTC) | Platných letisko-hodín |
|---|---|---|
| tréning | 1. 1.–30. 8. 17:00 | 27 230 |
| validácia | 1. 9.–30. 10. 17:00 | 6 666 |
| test | 1. 11.–31. 12. | 6 731 |

Počasie v hlavnom teste: 5 451 h Jasna, 618 h slabého dažďa, 113 h silného dažďa, 549 h hmly a
**0 h snehu**. Validácia (september–október) má iba 30 h silného dažďa, takže ladenie hyperparametrov
na nej počasie takmer nezohľadní.

**Štvrťročné foldy:** test je postupne Q1 až Q4, tréning tvorí zvyšok roka a validácia je posledný
mesiac tréningu. Spojené testy všetkých 4 foldov pokryjú každú platnú hodinu roka práve raz,
**vrátane všetkých 61 hodín snehu (všetky vo folde Q1)**. Fold Q3 (júl–september) má v teste iba 8 h
silného dažďa, takže jeho výsledok pre silný dážď je takmer bez informácie. Hodnotenie po počasí
preto robíme nad spojenými predikciami 4 foldov. Platí pri tom upozornenie, že tréning foldov Q1–Q3
obsahuje aj neskoršie mesiace.

## 1.8 Baseline modely

(`src/baselines/`; predikcie `results/preds_<model>_<split>.npz` vo formáte dátového kontraktu,
metriky `baseline_*.csv`, obr. 1.13)

*Tabuľka 1.7: Baseline modely.*

| Model | Opis |
|---|---|
| persistence | posledné platné *y* na letisku (do 24 h späť) |
| sezónny priemer | priemer z tréningu podľa letisko × miestna hodina × deň v týždni |
| sezónny + AR(1) | sezónny priemer + posledná odchýlka × φ_h; φ = 0,41 / 0,33 / 0,24 pre h = 1 / 3 / 6, odhadnuté na tréningu |
| lineárny VARX | Ridge regresia z celého normalizovaného okna 24 × 6 × 22 na 3 × 6 výstupov; α vybrané na validácii, prefit na tréning + validácia |

Lineárny VARX je klasický lineárny model priestorovo-časovej autoregresie z prednášok [24] s exogénnymi
vstupmi počasia. Slúži ako referencia, ktorú by mali neurónové modely prekonať.

*Tabuľka 1.8: Baseline modely na hlavnom teste (november–december), MAE v minútach, v zátvorke 95 % blokový bootstrap po dňoch [14].*

| Model | h = 1 | h = 3 | h = 6 | RMSE h = 1 |
|---|---|---|---|---|
| persistence | 8,29 (7,7–8,9) | 9,40 | 10,51 | 12,27 |
| sezónny priemer | 8,62 (7,9–9,5) | 8,62 | 8,62 | 13,75 |
| sezónny + AR(1) | 7,53 (7,0–8,2) | 7,88 | **8,19** | 11,36 |
| lineárny VARX | **6,76** (6,3–7,3) | **7,52** | 8,31 | **10,15** |

*Tabuľka 1.9: MAE baseline modelov podľa počasia (min), h = 1, spojené 4 foldy.*

| Kategória (n hodín) | persistence | sezónny | sez. + AR(1) | VARX |
|---|---|---|---|---|
| Jasno (35 752) | 8,33 | 7,91 | 7,25 | **6,47** |
| Dážď slabý (2 634) | 9,06 | 8,84 | 8,01 | **7,24** |
| Hmla (1 657) | 8,49 | 9,16 | 7,82 | **7,45** |
| Sneh (61) | 11,34 | 10,01 | 9,10 | **8,85** |
| Dážď stredný/silný (301) | 12,16 | 13,55 | 10,80 | **9,02** |

![Obrázok 1.13](../results/figures/A/A5_baseline.png)

*Obrázok 1.13: Baseline modely: MAE na hlavnom teste podľa horizontu (vľavo) a podľa počasia pri h = 1 na spojených 4 foldoch (vpravo), 95 % CI.*

Závery z baseline modelov:

* Pri h = 1 je VARX o 18 % lepší ako persistence. Pri h = 6 ho dobehne jednoduchý sezónny model
  s utlmenou odchýlkou (8,19 vs. 8,31). Pri dlhšom horizonte sa krátka pamäť stráca a zostáva najmä
  sezónny profil (zhoduje sa s ACF v 1.4).
* Pri silnom daždi sú chyby všetkých baseline modelov o 40–70 % vyššie ako za jasna. Je to kategória,
  na ktorej majú neurónové modely najviac priestoru ukázať prínos.
* **Referencia pre modely C a D:** MAE 6,8 / 7,5 / 8,2 min pre h = 1 / 3 / 6 na hlavnom teste (najlepší
  baseline pre každý horizont: VARX pri h = 1 a 3, sezónny + AR(1) pri h = 6). Model,
  ktorý tieto hodnoty neprekoná, neospravedlní svoju zložitosť.

## 1.9 Zhrnutie zistení a odporúčania pre modely

1. **Cieľ je šikmý a zašumený:** 5,2 % letov nesie 57 % minút meškania a malé letiská (PDX, SJC) majú
   v hodine medián iba 9 odletov. Preto *y* orezávame na 360 min, maskujeme hodiny s menej ako
   3 odletmi a hodnotíme po letiskách.
2. **Silná denná a týždenná periodicita** (ACF pri 24 h 0,17–0,32, pri 7 dňoch 0,17–0,32) a krátka
   pamäť anomálie (0,42 pri 1 h, 0,23 pri 6 h). Okno L = 24 h a cyklické príznaky času sú oprávnené.
3. **Ročný priebeh meškania nekopíruje počasie:** najhorší je august (12,9 min) takmer bez počasia,
   najlepší september (4,8 min). Sezónnu zložku modely nemôžu vysvetliť počasím.
4. **Počasie zvyšuje meškanie postupne a lokálne:** silný dážď +9,1 min, hmla +3,5 min, sneh +6,0 min
   (len 61 h). Dážď v SFO (+20 min) a hmla v SEA (+13 min) sú silné, hmla v LAX ani PDX nemá účinok.
5. **Počasie pôsobí nepriamo a s oneskorením:** priamy `WeatherDelay` tvorí iba 1,7 % minút, meškanie
   sa po začiatku dažďa kumuluje 2–4 h a doznieva 3–4 h. Preto má zmysel minulé počasie aj prenos
   meškania po grafe letov.
6. **Rok 2018 je typický tvarom, ale suchší** (−12 % udalostí). Testovací november bol v Bay Area
   mimoriadne daždivý. Sneh je hodnotiteľný iba cez štvrťročné foldy.
7. **Referencia je lineárny VARX** s MAE 6,8 min pri h = 1. Najväčšie chyby majú baseline modely pri
   silnom daždi (9–14 min).

**Obmedzenia:**

* Hodinový cieľ *y* je priemer z plánovaných odletov v danej hodine. Jeho hodnota sa definitívne
  ustáli až po skutočnom odlete meškajúcich lietadiel, takže posledná hodina vstupného okna je
  v skutočnej prevádzke známa iba čiastočne. Pri všetkých modeloch aj baseline modeloch je efekt
  rovnaký, porovnanie je preto férové.
* Kategórie počasia vychádzajú z udalostí jednej stanice na letisku. Prípadné chýbajúce záznamy
  stanice sa javia ako Jasno.

---

### Reprodukcia

```bash
py -3.11 -m src.data.clean_flights          # ~50 s, lety -> data/interim/
py -3.11 -m src.data.weather_hourly         # ~20 s, počasie -> data/interim/
py -3.11 -m src.data.build_processed        # data/processed/ (kontrakt)
py -3.11 -m src.baselines.baselines         # baseline predikcie + metriky
py -3.11 -m src.analysis.temporal.run_all   # tabuľky a obrázky tejto kapitoly
```


# 2 Priestorová a priestorovo-časová analýza a závery

*Autor kapitoly: osoba B. Kód: `src/graph/`, `src/analysis/spatial/`. Všetky čísla sú reprodukovateľné
príkazmi na konci kapitoly; tabuľky sú v `results/tables/B/`, obrázky v `results/figures/B/`, kľúčové
čísla v `results/tables/B/key_numbers.json`.*

Kapitola 1 opísala dáta a časovú štruktúru meškania na každom letisku zvlášť. Táto kapitola sa pýta,
**ako sa vplyv počasia líši medzi letiskami a ako sa počasie a meškanie šíria v priestore a čase**.
Odpovedáme na tri otázky, ktoré priamo určujú návrh modelov:

1. Ktoré letiská sú si „blízke“ – geograficky, letovou sieťou, alebo vôbec? (matice susednosti pre TGCN)
2. Šíri sa počasie a meškanie medzi letiskami, ktorým smerom a s akým oneskorením?
3. Prečo je priamy podiel počasia na meškaní taký malý a kade sa jeho účinok skutočne prenáša?

Analýza pracuje s rokom 2018 (8 760 hodín × 6 letísk, UTC) a s panelom osoby A. Kde hovoríme
o **anomálii meškania**, ide o hodinový cieľ *y* mínus jeho priemer pre letisko × miestnu hodinu × deň
v týždni (rovnaká definícia ako v 1.5). Odstraňuje dennú a týždennú periodicitu, takže korelácie nie
sú len dôsledkom toho, že všetky letiská majú špičku v rovnakom čase. Intervaly spoľahlivosti sú
z **blokového bootstrapu po dňoch** [14] (prevzorkujú sa celé dni), pretože susedné hodiny nie sú nezávislé.

---

## 2.1 Graf letísk a matice susednosti

(`src/graph/adjacency.py`, obr. 2.1, `data/processed/adj_*.npy`)

Pre TGCN sme pripravili tri matice 6 × 6 v poradí `[SEA, PDX, SFO, SJC, LAX, SAN]`. Každá zodpovedá
inej hypotéze o tom, čo letiská spája:

*Tabuľka 2.1: Matice susednosti grafu letísk pre TGCN.*

| Matica | Konštrukcia | Hypotéza |
|---|---|---|
| `adj_chain` | susedia v reťazci SEA–PDX–SFO–SJC–LAX–SAN zo zadania, váha 1 | topológia zo zadania |
| `adj_dist` | Gaussovo jadro w<sub>ij</sub> = exp(−d<sub>ij</sub>² / σ²) z haversinovej vzdialenosti staníc, σ = 501 km (smerodajná odchýlka vzdialeností), váhy < 0,1 sa nulujú | podobné počasie blízkych letísk |
| `adj_flights` | počet plánovaných letov medzi dvojicou v roku 2018 (oba smery), delený maximom | prenos meškaní cez lietadlá |

Diagonála je 0; GCN vrstva si slučky (A + I) a symetrickú normalizáciu pridá sama. Ablácia
„bez priestoru“ (A = I) je dostupná ako `load_adj("identity")`.

Matice sa výrazne líšia:

* **`adj_dist` rozdelí graf na dve časti**, {SEA, PDX} a {SFO, SJC, LAX, SAN}: PDX–SFO je 887 km,
  čo je za prahom. Severozápad a Kalifornia sú pre počasie oddelené oblasti.
* **`adj_flights` je takmer opačná ako vzdialenosť.** Najsilnejšia hrana je SFO–LAX (≈ 15 150 letov
  ročne v každom smere), kým SFO–SJC (49 km) nemajú medzi sebou ani jeden let.

*Pre modely:* voľba matice nie je technický detail. Každá matica kóduje iný mechanizmus a porovnanie
TGCN s nimi je priamy test, ktorý mechanizmus prevláda (2.10).

![Obrázok 2.1](../results/figures/B/B0_matice_susednosti.png)

*Obrázok 2.1: Matice susednosti grafu letísk pre TGCN (hrúbka hrany zodpovedá váhe).*

## 2.2 Účinok počasia sa líši medzi letiskami

(obr. 2.2, 2.3, `B1_ucinok_pocasia_po_letiskach.csv`, `B2_letiska_prehlad.csv`)

**Skladba počasia** (obr. 2.2): sever má počasie častejšie (SEA 18,6 %, PDX 16,7 % hodín, hlavne dážď),
juh menej a hlavne hmlu (LAX 10,1 %, z toho 662 h hmly; SAN 4,8 %). Sneh je iba v SEA (24 h) a PDX
(45 h). Najväčšie priemerné meškanie má SFO (10,0 min), najmenšie PDX (4,5 min).

![Obrázok 2.2](../results/figures/B/B2_mapa_letisk.png)

*Obrázok 2.2: Vľavo letiská (veľkosť = počet odletov, farba = priemerné meškanie, hrany = lety medzi letiskami) a meteostanice regiónu, vpravo skladba počasia po letiskách (2018).*

**Účinok počasia** sme merali ako rozdiel anomálie meškania v danej kategórii oproti Jasnu **na tom
istom letisku** (min, 95 % CI):

*Tabuľka 2.2: Účinok počasia na anomáliu meškania oproti Jasnu na tom istom letisku (min, 95 % CI).*

| Letisko | Dážď slabý | Dážď stredný/silný | Hmla | Sneh |
|---|---|---|---|---|
| SEA | +0,3 (−0,9; 1,6) | +4,3 (0,9; 8,4) | **+13,5 (5,2; 24,4)** | +9,2 (4,1; 14,5) |
| PDX | 0,0 (−1,1; 1,0) | +0,2 (−2,9; 3,7) | +2,6 (0,7; 4,5) | +4,3 (−1,8; 9,1) |
| SFO | **+14,5 (8,1; 21,4)** | **+21,3 (14,1; 32,0)** | +6,3 (2,3; 11,2) | – |
| SJC | +2,4 (−0,8; 5,5) | +10,1 (1,5; 22,1) | +0,5 (−2,1; 3,4) | – |
| LAX | +9,7 (4,2; 15,7) | +16,7 (9,6; 26,1) | +0,6 (−0,6; 1,8) | – |
| SAN | +2,0 (0,2; 3,7) | +10,9 (4,5; 16,3) | +6,6 (1,3; 13,4) | – |

* Rovnaký typ počasia má na rôznych letiskách úplne iný účinok. Slabý dážď je v SFO +14,5 min, v PDX
  nula. Hmla je v SEA +13,5 min, v LAX (581 hodín) a SJC (370 hodín) bez účinku.
* **Formálny test:** v regresii anomálie na letisko × kategóriu (bez snehu, klastrovo robustné chyby
  po dňoch) je interakcia vysoko významná, F(15, 364) = 5,5, p ≈ 4·10⁻¹⁰. Účinok počasia teda nie je
  jeden spoločný posun, ale vlastnosť konkrétneho letiska.

![Obrázok 2.3](../results/figures/B/B1_ucinok_pocasia_po_letiskach.png)

*Obrázok 2.3: Účinok počasia na anomáliu meškania podľa letiska a kategórie (95 % CI).*

*Pre modely:* model musí mať príznaky počasia na úrovni uzla a musí vedieť naučiť rôznu citlivosť
letísk. Pri zdieľaných váhach (TGCN aj ConvLSTM zdieľajú parametre medzi uzlami/bunkami) to musí
zachytiť cez interakciu s historickým meškaním uzla; je to jedno z miest, kde môžu modely zlyhať.

## 2.3 Korelácie medzi letiskami a vzdialenosť

(obr. 2.4, `B3_korelacie_dvojic.csv`, `B3_mantel.csv`)

Pre všetkých 15 dvojíc letísk sme porovnali koreláciu s ich vzdialenosťou. Súlad celej korelačnej
matice s maticou susednosti meria **Mantelov test** [16]: korelácia horných trojuholníkov dvoch matíc,
p-hodnota z **všetkých 720 permutácií** označení letísk (pri 6 uzloch sa dá spočítať presne).

*Tabuľka 2.3: Mantelov test: súlad korelácií medzi letiskami so vzdialenosťou a s maticami susednosti.*

| Premenná | Mantel r s −vzdialenosťou (p) | najlepšia matica |
|---|---|---|
| počasie hodinovo 2018 | 0,78 (0,004) | `adj_dist` r = 0,93 |
| dážď denne 2016–2022 | 0,96 (0,001) | `adj_dist` r = 0,93 |
| anomália meškania hodinovo | 0,52 (0,036) | **`adj_flights` r = 0,61 (0,042)** |
| anomália meškania denne | 0,55 (0,025) | `adj_chain` r = 0,43 (0,028) |

* **Počasie silne závisí od vzdialenosti.** Denná korelácia dažďa: SFO–SJC 0,78, SEA–PDX 0,66,
  LAX–SAN 0,55, SEA–SAN 0,02 (potvrdzuje predbežné čísla). S letovou sieťou počasie nesúvisí
  (`adj_flights` r = −0,22).
* **Meškanie od vzdialenosti závisí oveľa slabšie.** Všetky hodinové korelácie anomálií sú v úzkom
  pásme 0,16–0,35 – aj SEA–SAN (1 692 km) má 0,19. Najviac korelujú dvojice spojené mnohými letmi
  (SFO–LAX 0,35, LAX–SAN 0,31). SFO–SJC majú rovnaké počasie (0,49), ale meškanie iba 0,18.

*Pre modely:* počasie a meškanie majú odlišnú priestorovú štruktúru. Pre počasie je prirodzeným
grafom vzdialenosť, pre meškanie skôr letová sieť (hodinovo), a veľká časť korelácie je spoločná
všetkým letiskám (2.4).

![Obrázok 2.4](../results/figures/B/B3_korelacie_vs_vzdialenost.png)

*Obrázok 2.4: Korelácia medzi letiskami podľa vzdialenosti – pri počasí klesá výrazne, pri meškaní slabo.*

## 2.4 Moranovo I na grafe letísk

(obr. 2.5, `B4_moran_globalne.csv`, `B4_moran_panel.csv`, `B4_moran_lokalne.csv`)

**Globálne Moranovo I** (Moran [18]; prednáška 04 [24]): hodnoty centrujeme, z<sub>i</sub> = y<sub>i</sub> − ȳ, a

  I = (n / S₀) · zᵀWz / zᵀz,  S₀ = Σᵢ Σⱼ wᵢⱼ,  E₀(I) = −1/(n − 1) = −0,2 pre n = 6.

Maticu W riadkovo štandardizujeme (každý sused sa váži podielom), takže S₀ = n. Overili sme, že
s pôvodnou (nenormalizovanou) W vychádzajú rovnaké závery (priemerné I<sub>t</sub> pre meškanie
−0,19 až −0,20 pri oboch voľbách). Významnosť posudzujeme permutačným testom cez všetkých 720 permutácií.

**(a) Moranovo I v každej hodine** (centrovanie cez 6 letísk v danej hodine, 5 931 hodín so všetkými
letiskami platnými):

*Tabuľka 2.4: Priemerné Moranovo I v jednotlivých hodinách (E₀ = −0,2).*

| Premenná | `adj_chain` | `adj_dist` | `adj_flights` |
|---|---|---|---|
| anomália meškania | −0,187 | −0,187 | −0,195 |
| závažnosť počasia | −0,043 | **+0,009** | −0,223 |

* Pre **meškanie** je priemerné I<sub>t</sub> takmer presne E₀ = −0,2 pri všetkých maticiach.
  V jednotlivej hodine teda susedné letiská nie sú podobnejšie ako nesusedné.
* Pre **počasie** je I<sub>t</sub> s `adj_dist` (+0,009, CI −0,02 až 0,04) zreteľne nad E₀: susedné
  letiská majú počasie častejšie naraz. S `adj_flights` (−0,22) priestorová autokorelácia počasia nie je.
* Pri 6 uzloch je test v jednej hodine slabý. Pri binárnej premennej (počasie 0/1) sa p < 0,05
  nedá dosiahnuť vôbec – napr. pri dvoch letiskách s dažďom existuje iba 15 rôznych rozmiestnení, takže
  najmenšie možné p je 1/15. Preto hodnotíme priemer I<sub>t</sub> cez rok, nie podiel významných hodín.

**(b) Panelové (priestorovo-časové) Moranovo I** – rovnaký vzorec so súčtom cez hodiny aj letiská,
každé letisko štandardizované v čase:
I = Σₜ zₜᵀWzₜ / Σₜ zₜᵀzₜ (= vážený priemer korelácií susedov). Odpovedá na otázku „sú susedia v čase
podobnejší ako nesusedia?“. Spočítali sme ho aj po odstránení **spoločného šoku** (priemeru cez 6 letísk
v každej hodine):

*Tabuľka 2.5: Panelové Moranovo I so spoločným šokom a bez neho.*

| Premenná | so spoločným šokom | bez spoločného šoku |
|---|---|---|
| počasie (`adj_dist`) | **0,29 (p = 0,003)** | **0,07 (p = 0,019)** |
| meškanie (`adj_flights`) | **0,25 (p = 0,024)** | −0,19 (p = 0,20) |
| meškanie (`adj_dist`) | 0,26 (p = 0,12) | −0,16 (p = 0,05) |

* **Počasie** je skutočný lokálny priestorový proces: susedia podľa vzdialenosti sú si podobní aj po
  odstránení toho, čo je spoločné celému pobrežiu.
* **Meškanie** je kladne autokorelované iba pozdĺž letovej siete a táto podobnosť **zmizne po
  odstránení spoločného šoku**. Spoločná zložka vysvetľuje **36 % rozptylu** hodinových anomálií.
  Letiská sa teda pohybujú spolu hlavne preto, že ich zasiahne rovnaký systémový vplyv (preťaženie
  siete, celoštátne obmedzenia), nie preto, že jedno „nakazí“ suseda.

**(c) Lokálne Moranovo Iᵢ** (Anselin [1]; prednáška 04): Iᵢ = (zᵢ / m₂) · (Wz)ᵢ, m₂ = (1/n) Σ zᵢ², s klasifikáciou
do kvadrantov high–high / low–low / high–low / low–high a **lokálnym permutačným testom** (hodnota
letiska i ostáva, ostatných 5 sa permutuje, 5! = 120 permutácií, obojstranne). Overili sme, že priemer
Iᵢ sa rovná globálnemu I.

* Lokálny test má pri 6 uzloch veľmi malú silu. SEA a PDX majú v `adj_dist` jediného suseda, takže
  najmenšie dosiahnuteľné p je 0,4 (významnosť nemožná). Pre meškanie je významných 2,6–4,7 % hodín,
  čo nie je viac ako pri náhodnosti (≈ 5 %). Lokálne zhluky meškaní sme nenašli.
* Opisne sú kvadranty informatívne. V hodinách, keď je na letisku počasie (`adj_dist`):

*Tabuľka 2.6: Kvadranty lokálneho Moranovho I v hodinách s počasím na letisku (`adj_dist`).*

| | SEA | PDX | SFO | SJC | LAX | SAN |
|---|---|---|---|---|---|---|
| high–high (počasie aj u susedov) | 42 % | 47 % | **58 %** | 41 % | **15 %** | 35 % |
| high–low (počasie iba lokálne) | 55 % | 51 % | 40 % | 56 % | **83 %** | 61 % |

  Počasie v SFO prichádza väčšinou spolu so susedmi (frontálne systémy), počasie v LAX je takmer vždy
  lokálne (pobrežná hmla – tá, ktorá podľa 2.2 nemá účinok).

*Pre modely:* informácia od susedov má zmysel pre počasie (hlavne SFO a okolie), pre meškanie skôr
cez spoločnú systémovú zložku než cez lokálne šírenie.

![Obrázok 2.5](../results/figures/B/B4_moran.png)

*Obrázok 2.5: Moranovo I pre meškanie a počasie na grafe letísk.*

## 2.5 Krížové korelácie s posunom: počasie v i → meškanie v j

(obr. 2.6, `B5_krizove_korelacie.csv`, `B5_krizove_korelacie_suhrn.csv`)

Korelácia závažnosti počasia na letisku i v čase t s anomáliou meškania na letisku j v čase t + k,
k = 0–24 h. Nulové pásmo sme získali kruhovým posunom radu počasia o 7–358 dní (zachová autokoreláciu
oboch radov, zruší skutočnú väzbu); 95 % prah je |r| ≈ 0,03–0,09 podľa dvojice.

* **Vlastné počasie s oneskorením:** SEA r = 0,23 pri k = 4 h, SFO 0,19 pri k = 3 h, SAN 0,16 pri
  k = 1 h, LAX 0,09 pri k = 1 h. Maximum nie je pri k = 0 – meškanie sa po začiatku počasia kumuluje
  (zhoda s 1.5).
* **Cudzie počasie aj vtedy, keď je na j Jasno** (podmienená verzia, okno t … t+k bez počasia na j):
  SJC → SFO 0,11 pri 5 h, SEA → PDX 0,09 pri 13 h, SFO → SAN 0,09 pri 3 h, SJC → SAN 0,08 pri 15 h.
  Počasie na inom letisku teda nesie informáciu o meškaní na j, ktorú vlastné počasie j neobsahuje.
* Opatrnosť: časť vzťahov na veľkú vzdialenosť (napr. SJC → SEA 0,13 pri 15 h) je zrejme spoločný
  šok – veľké búrky v Kalifornii prichádzajú v dňoch, keď je zle v celej sieti.

*Pre modely:* počasie pozorované do času T na susedných letiskách obsahuje informáciu o meškaní na
j v T + 1 až T + 15 h. Graf alebo mriežka, ktorá túto informáciu prenesie, môže pomôcť hlavne pri
horizontoch 3 a 6 h.

![Obrázok 2.6](../results/figures/B/B5_krizove_korelacie.png)

*Obrázok 2.6: Krížové korelácie počasia na letisku *i* s anomáliou meškania na letisku *j* podľa posunu *k*.*

## 2.6 Advekcia: zrážky sa presúvajú zo severu na juh

(obr. 2.7, `B6_advekcia.csv`, `B6_advekcia_po_rokoch.csv`, `B6_advekcia_denne.csv`)

Hodinové krížové korelácie zrážkových udalostí (bez hmly, ktorá je lokálna) za 2016–2022, posun
−48 až +48 h; kladný posun znamená, že zrážky sú na severe skôr. Asymetria = rozdiel súčtu korelácií
pre posuny +1…+24 h a −24…−1 h, normalizovaný.

*Tabuľka 2.7: Advekcia zrážok pozdĺž pobrežia (2016–2022).*

| Dvojica | Vzdialenosť | Posun maxima | Rýchlosť | Rokov so smerom sever → juh |
|---|---|---|---|---|
| SEA → PDX | 207 km | 0 h | – (súčasne) | 7/7 |
| PDX → SFO | 887 km | 10 h | ≈ 89 km/h | 6/7 |
| SFO → SJC | 49 km | 1 h | ≈ 49 km/h | 7/7 |
| SJC → LAX | 497 km | 10 h | ≈ 50 km/h | 7/7 |
| SFO → LAX | 544 km | 13 h | ≈ 42 km/h | 7/7 |
| LAX → SAN | 174 km | 4 h | ≈ 44 km/h | 7/7 |

* Zrážkové systémy sa pozdĺž pobrežia posúvajú na juh rýchlosťou **≈ 40–50 km/h**, čo je typická
  rýchlosť frontov. Smer platí v každom zo 7 rokov pre všetky kalifornské dvojice.
* Denné korelácie s posunom 1 deň potvrdzujú predbežné čísla: SJC(t) → LAX(t+1) 0,36 vs. opačne 0,25;
  SFO → SAN 0,35 vs. 0,14.
* Pre SEA–SAN (1 692 km) sú korelácie prakticky nulové (max 0,04), index asymetrie tam nemá zmysel.

*Pre modely:* počasie na severe predpovedá počasie na juhu o 4–13 h. Je to informácia, ktorú model
s priestorovou zložkou môže využiť (najmä pre LAX a SAN pri h = 6 h). Všetky naše matice sú však
symetrické; smer sever → juh by zachytila iba smerová matica alebo konvolúcia na mriežke, ktorá sa
smer naučí (ConvLSTM, CNN-LSTM s variantom E2).

![Obrázok 2.7](../results/figures/B/B6_advekcia.png)

*Obrázok 2.7: Advekcia: krížové korelácie zrážok medzi letiskami podľa posunu (2016–2022).*

## 2.7 Priestorovo-časový semivariogram a separabilita

(obr. 2.8, `B7_semivariogram_*.csv`, `B7_separabilita.csv`)

Empirický priestorovo-časový semivariogram (Cressie a Wikle [5]; prednáška 06 [24])

  γ(h, u) = 1 / (2 N(h, u)) · Σ [Z(sᵢ, t) − Z(sⱼ, t + u)]²

cez dvojice letísk v triede vzdialenosti h a časy t, kde sú obe hodnoty platné. Premenné sme
štandardizovali na každom letisku (rozptyl 1), takže γ ≈ 1 − ρ (ρ je korelácia).

*Tabuľka 2.8: Priestorový semivariogram γ(h, 0) podľa vzdialenosti.*

| h (km) | 49 | 175–207 | 497–719 | 887–1 122 | 1 345–1 692 |
|---|---|---|---|---|---|
| γ(h, 0) – počasie | 0,55 | 0,74 | 0,95 | 0,96 | 0,98 |
| γ(h, 0) – meškanie | 0,83 | 0,73 | 0,72 | 0,79 | 0,81 |

*Tabuľka 2.9: Časový semivariogram γ(0, u) podľa posunu.*

| u (h) | 1 | 3 | 6 | 24 |
|---|---|---|---|---|
| γ(0, u) – počasie | 0,22 | 0,50 | 0,68 | 0,78 |
| γ(0, u) – meškanie | 0,55 | 0,62 | 0,69 | 0,83 |

* **Počasie má klasický priestorový dosah:** γ rastie so vzdialenosťou a nad ≈ 500 km je takmer 1
  (počasie už nesúvisí). V čase je pamäť krátka (γ = 0,5 už po 3 h), čo zodpovedá krátkym udalostiam.
* **Meškanie je vo vzdialenosti takmer ploché** (0,72–0,83): rovnaká čiastočná podobnosť pri 49 km
  aj 1 700 km. Je to ten istý spoločný šok ako v 2.4, nie šírenie podľa vzdialenosti.

**Separabilita.** Separabilný model predpokladá ρ(h, u) = ρ(h, 0) · ρ(0, u) / ρ(0, 0) – priestor
a čas sa dajú modelovať oddelene. Index neseparability = priemer rozdielu skutočnej a separabilnej
korelácie cez h > 0 a u ∈ {1, 3, 6, 12, 24}; interval je z blokového bootstrapu po týždňoch.

* **Meškanie je neseparabilné:** 0,093 (95 % CI 0,016–0,148). Väzba medzi letiskami pretrváva v čase
  dlhšie, než by zodpovedalo súčinu – pomaly sa meniaca spoločná zložka plus rýchly lokálny šum.
* **Počasie:** pri 49 km je rozdiel veľký (+0,19 až +0,23 pri u = 3–24 h, oblasť SFO–SJC zostáva zasiahnutá dlhšie ako jedna stanica),
  celkový index je 0,066, ale interval (−0,087; 0,155) obsahuje nulu. Zrážkových týždňov je v roku 2018
  málo a bootstrap je široký.

*Pre modely:* neseparabilita meškania podporuje modely, ktoré spájajú priestor a čas v jednej
rekurentnej bunke (TGCN: grafová konvolúcia vnútri GRU; ConvLSTM: konvolúcie v bránach LSTM), oproti
CNN-LSTM, ktorý spracuje najprv priestor a potom čas.

![Obrázok 2.8](../results/figures/B/B7_semivariogram.png)

*Obrázok 2.8: Priestorovo-časový semivariogram počasia a meškania.*

## 2.8 Šírenie meškaní po letoch

(obr. 2.9–2.12, tabuľky `B8*`)

**Rotácie lietadiel.** Každý prílet lietadla (`Tail_Number`) na jedno zo 6 letísk sme spárovali
s jeho najbližším ďalším odletom z toho istého letiska (plánovaná otočka 20 min – 6 h): **564 430
rotácií**.

* Ak lietadlo priletí s meškaním > 15 min, odletí s meškaním > 15 min v **63 %** prípadov; pri včasnom
  prílete v **7,7 %**. Najviac v SJC (82 %) a SAN (76 %), ktoré majú najkratšie otočky (medián 40
  a 48 min).
* Rozhoduje rezerva na otočku: pri prílete s meškaním 60–120 min a otočke do 60 min odletí lietadlo
  v priemere o 82 min neskôr, pri otočke nad 120 min iba o 8 min.
* `LateAircraftDelay` tvorí 40–60 % minút meškania odletov z našich letísk.

![Obrázok 2.9](../results/figures/B/B8a_rotacie.png)

*Obrázok 2.9: Vľavo prenos meškania cez otočku lietadla, vpravo pravdepodobnosť meškajúceho odletu podľa meškania príletu lietadla.*

**Meškanie príletu z X podľa počasia v X** (lety medzi 6 letiskami): pri daždi v SFO prilietajú lety
z SFO s meškaním 29–34 min (za Jasna 7 min), pri daždi v LAX 22–29 min (3 min), pri hmle v SEA 20 min
(1,4 min). Hmla v LAX ani tu nemá účinok (3,8 min).

![Obrázok 2.10](../results/figures/B/B8b_meskanie_priletu_podla_pocasia_v_X.png)

*Obrázok 2.10: Meškanie príletu z letiska X podľa počasia v X.*

**Prenos počasia cez lietadlá.** Porovnali sme meškanie nasledujúceho odletu z letiska j podľa toho,
či prichádzajúce lietadlo odlietalo z X s počasím alebo za Jasna – **iba pre odlety, keď je na j
Jasno** (Δ min, 95 % CI z bootstrapu po dňoch):

*Tabuľka 2.10: Prenos počasia cez lietadlá: zmena meškania odletu z *j* pri Jasne na *j*, ak lietadlo prišlo z X s počasím (min, 95 % CI).*

| Počasie v X → odlet z j | Δ meškania odletu z j |
|---|---|
| SFO → SAN | **+29,6 (23,4; 36,1)** |
| SFO → LAX | **+17,4 (11,1; 24,9)** |
| SFO → PDX | +13,1 (5,5; 21,9) |
| SFO → SEA | +9,7 (3,5; 17,7) |
| LAX → SAN | +8,1 (3,5; 12,8) |
| SEA → PDX | +6,8 (1,5; 13,1) |

* Matica tohto prenosu **zodpovedá letovej sieti** (Mantel s `adj_flights` r = 0,60, p = 0,044),
  nie vzdialenosti (`adj_dist` r = −0,07). Je to priamy dôkaz, že meškania sa šíria po lietadlách.
* **SFO je hlavný „exportér“ meškaní:** jeho počasie zhorší odlety na všetkých veľkých letiskách siete.

![Obrázok 2.11](../results/figures/B/B8c_prenos_pocasia_cez_lietadla.png)

*Obrázok 2.11: Prenos počasia cez lietadlá: zmena meškania odletu z *j* podľa počasia na letisku, odkiaľ lietadlo prišlo.*

**„Dovezené počasie“ ako hodinový príznak** (podiel príletov v hodine, ktoré odleteli z letiska
s počasím): korelácia s anomáliou meškania na j pri Jasne na j je slabá, r ≤ 0,07 (najviac SAN a PDX),
podobne ako počasie susedov vážené `adj_flights`. Silný efekt na jednotlivých letoch sa v hodinovom
priemere rozriedi, pretože v jednej hodine priletí z letiska s počasím iba pár lietadiel.

![Obrázok 2.12](../results/figures/B/B8d_dovezene_pocasie.png)

*Obrázok 2.12: „Dovezené počasie“ ako hodinový príznak a jeho korelácia s anomáliou meškania.*

*Pre modely:* ak má graf pomôcť pri meškaní, mal by to byť graf letov. Očakávaný hodinový prínos je
však malý a sústredený do hodín s dažďom v SFO.

## 2.9 Príčiny meškania: prečo je priamy podiel počasia iba 1–4 %

(obr. 2.13, `B9a_*`, `B9b_*`, `B9c_siroky_podiel_pocasia.csv`)

BTS delí minúty meškania letu (iba pri `ArrDelay ≥ 15`) na dopravcu, počasie, NAS (letová prevádzka),
bezpečnosť a meškajúce lietadlo. Pre každé letisko a typ počasia sme spočítali **nadbytok minút na let
oproti Jasnu na tom istom letisku** a rozložili ho podľa príčin – zvlášť pre odlety (počasie pri
odlete) a prílety (počasie v cieli).

* **Počasie, ktoré zníži kapacitu, sa zapisuje ako NAS.** Prílety do SFO pri silnom daždi majú nadbytok
  **+43,8 min/let, z toho NAS +35,1 min (80 %)**, priame počasie iba +2,3 min. Podobne LAX (NAS +12,3
  z +14,7 min) a SAN (+9,4 z +10,3 min). `WeatherDelay` je podľa definície BTS iba pre „extrémne“
  počasie; dážď a hmla, ktoré znížia počet príletov za hodinu, patria pod NAS.
* **Počasie sa prenáša ako meškajúce lietadlo.** Odlety zo SFO pri silnom daždi: z nadbytku +20,4 min
  je **LateAircraft +10,9 min (54 %)**; LAX +9,7 z +14,8 min.
* Výnimkou je **sneh v SEA**, kde dominuje priame počasie (+4,8 min, odmrazovanie) a NAS (+10,2 min).
* **Strana príletu je väčšia ako strana odletu** (SFO 43,8 vs. 20,4 min).

**Širší odhad podielu počasia** = `WeatherDelay` + nadbytok NAS v hodinách s počasím (pri odlete
alebo v cieli) + nadbytok LateAircraft pri odletoch, ktorých lietadlo priletelo z letiska s počasím:

*Tabuľka 2.11: Podiel minút meškania pripísaný počasiu: priamy `WeatherDelay` a širší odhad.*

| | SEA | PDX | SFO | SJC | LAX | SAN | **spolu** |
|---|---|---|---|---|---|---|---|
| priamy `WeatherDelay` | 3,8 % | 1,5 % | 1,4 % | 0,8 % | 1,2 % | 1,6 % | **1,7 %** |
| širší odhad | 7,7 % | 5,6 % | 3,5 % | 3,4 % | 3,4 % | 5,0 % | **4,4 %** |

Skutočný vplyv počasia je asi **2,5× väčší**, ako ukazuje `WeatherDelay`, stále však ide len o ≈ 4–8 %
minút. Dôvody sú tri: (1) zníženie kapacity sa účtuje ako NAS, (2) prenos cez lietadlá ako LateAircraft,
(3) počasie je zriedkavé – iba 13 % odletov má počasie pri odlete alebo v cieli. Väčšinu meškania tvorí
dopravca, reťazenie meškaní počas dňa a vyťaženosť siete.

![Obrázok 2.13](../results/figures/B/B9_priciny_meskania.png)

*Obrázok 2.13: Rozklad nadbytočných minút meškania pri počasí podľa príčiny (odlety a prílety).*

*Pre modely:* počasie vysvetľuje malú časť celkového meškania, preto sa celková MAE vďaka počasiu
zlepší len málo. Rozdiely modelov treba hľadať v hodinách s počasím – presne preto hodnotíme po
kategóriách počasia.

---

## 2.10 Závery analýzy

1. **Účinok počasia je silne lokálny.** Rovnaké počasie má na rôznych letiskách rôzny účinok
   (interakcia F = 5,5, p ≈ 4·10⁻¹⁰): dážď v SFO +14,5 až +21,3 min, hmla v SEA +13,5 min, hmla v LAX
   a SJC bez účinku, PDX takmer necitlivé.
2. **Počasie je priestorový proces podľa vzdialenosti s dosahom ≈ 500 km.** Mantel s vzdialenosťou
   r = 0,96 (dážď 2016–2022), panelové Moranovo I s `adj_dist` 0,29 (p = 0,003), semivariogram nad
   500 km ≈ 1. Severozápad (SEA, PDX) a Kalifornia sú oddelené oblasti.
3. **Zrážky sa presúvajú zo severu na juh rýchlosťou ≈ 40–50 km/h** (SFO → LAX 13 h, LAX → SAN 4 h),
   konzistentne vo všetkých 7 rokoch.
4. **Meškania sa pohybujú spolu hlavne cez spoločný šok, nie cez lokálne šírenie.** Spoločná zložka
   vysvetľuje 36 % rozptylu hodinových anomálií; po jej odstránení priestorová autokorelácia meškaní
   zmizne. Hodinové Moranovo I meškania je ≈ E₀ = −0,2, semivariogram je vo vzdialenosti plochý.
5. **Tam, kde sa meškania šíria, šíria sa po letovej sieti.** Korelácie meškaní (Mantel `adj_flights`
   r = 0,61), panelové Moranovo I (`adj_flights` p = 0,024) aj prenos počasia cez lietadlá
   (r = 0,60) zodpovedajú `adj_flights`, nie vzdialenosti. Meškajúci prílet sa prenesie do odletu
   v 63 % prípadov; počasie v SFO zdrží odlety z SAN o +30 min a z LAX o +17 min aj pri Jasne.
6. **Počasie pôsobí nepriamo.** Priamy `WeatherDelay` je 1,7 % minút, širší odhad 4,4 %: zníženie
   kapacity sa účtuje ako NAS (80 % nadbytku pri daždi v SFO), prenos ako LateAircraft.
7. **Meškanie je priestorovo-časovo neseparabilné** (index 0,093, CI 0,016–0,148), čo zvýhodňuje
   modely so spojeným spracovaním priestoru a času.

## 2.11 Hypotézy pre modely (overia C a D)

*Tabuľka 2.12: Hypotézy H1–H8 pre modely.*

| # | Hypotéza | Z čoho plynie | Ako overiť |
|---|---|---|---|
| H1 | Najväčšie chyby budú pri **daždi v SFO a LAX** a **hmle v SEA**; hmla v LAX/SJC a počasie v PDX budú „ľahké“ (chyba ako za Jasna). | 2.2, 2.9 | MAE po letisko × kategória, s počtom hodín a CI |
| H2 | TGCN s **`adj_flights`** bude pre meškanie aspoň taký dobrý ako s `adj_dist` a `adj_chain`. | 2.3, 2.4, 2.8 | TGCN so 3 maticami, 3 seedy, Diebold–Mariano |
| H3 | Rozdiel medzi TGCN s ľubovoľnou maticou a abláciou A = I bude **malý na celkovej MAE**; prínos sa ukáže hlavne v hodinách s počasím. Časť prínosu bude len spoločný šok (A = I ho nevidí). | 2.4, 2.8 | TGCN (A = I) vs. TGCN (adj_*) po kategóriách počasia |
| H4 | Priestorová informácia pomôže najviac **SAN a LAX pri daždi v SFO** a pri horizontoch **3–6 h**. | 2.5, 2.6, 2.8 | chyba SAN/LAX v hodinách s počasím v SFO, po horizontoch |
| H5 | **Variant E2** (227 staníc) zlepší predikciu oproti E1 hlavne pre LAX a SAN pri h = 6 h, keď sa blíži front zo severu; pri hmle nepomôže. | 2.6, 2.4 (c) | ConvLSTM / CNN-LSTM E1 vs. E2 po letiskách a horizontoch |
| H6 | Modely so spojeným priestorom a časom (TGCN, ConvLSTM) budú aspoň také dobré ako CNN-LSTM. | 2.7 | porovnanie 3 modelov, rovnaký rozpočet ladenia |
| H7 | Zlepšenie oproti lineárnemu VARX (MAE 6,8 / 7,5 / 8,3 min) bude na celom teste **malé**, pretože počasie vysvetľuje ≈ 4 % minút meškania. | 2.9 | MAE celkovo vs. po kategóriách |
| H8 | O **snehu** (61 platných hodín, iba fold Q1) sa nedá urobiť spoľahlivý záver. | 1.5, 2.2 | šírka CI pre sneh vo fold Q1 |

## 2.12 Obmedzenia

* **Iba 6 uzlov.** Moranovo I, Mantelov test a lokálne testy majú pri 6 letiskách malú silu
  a hrubé p-hodnoty (najmenšie dosiahnuteľné p = 1/720 globálne, 0,017–0,4 lokálne). Preto opierame
  závery o panelové verzie a priemery cez rok, nie o jednotlivé hodiny.
* **Spoločný šok verzus príčinnosť.** Krížové korelácie (2.5) a prenos cez lietadlá (2.8) nie sú čisté
  kauzálne efekty: dni s dažďom v SFO bývajú horšie v celej sieti. Podmienka „na j je Jasno“ skreslenie
  zmenšuje, ale neodstraňuje.
* **Rezerva na otočku** predpokladá minimálny čas otočky 30 min; skutočný závisí od typu lietadla.
* **Príčiny meškania** sú v BTS vyplnené iba pri `ArrDelay ≥ 15` a ich priradenie hlási dopravca.
  Širší odhad podielu počasia je hrubý – NAS v hodinách s počasím môže obsahovať aj iné vplyvy.
* **Rok 2018 bol suchší** (−12 % udalostí, 1.6) a zrážkových týždňov je málo; test separability pre
  počasie je preto neurčitý. Advekciu sme preto odhadovali z rokov 2016–2022.
* Kategórie počasia vychádzajú z jednej stanice na letisku; chýbajúce záznamy stanice sa javia ako Jasno.

---

### Reprodukcia

```bash
python -m src.graph.adjacency               # matice adj_* -> data/processed/, B0_matice_susednosti.png
python -m src.analysis.spatial.run_all      # B1–B9 -> results/tables/B, results/figures/B (~1 min)
```

Jednotlivé časti: `src.analysis.spatial.spatial` (B1–B4), `.spatiotemporal` (B5–B7),
`.propagation` (B8), `.causes` (B9). Bootstrap a permutácie majú pevný seed, takže výstupy sú
rovnaké pri každom spustení a nezávisia od poradia.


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


# Zoznam zdrojov

1. Anselin, L. (1995). Local Indicators of Spatial Association – LISA. *Geographical Analysis*, 27(2),
   93–115.
2. Bureau of Transportation Statistics (2018). *Airline On-Time Performance Data (Reporting Carrier
   On-Time Performance)*. U.S. Department of Transportation. https://www.transtats.bts.gov/
3. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014).
   Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.
   In *Proceedings of EMNLP 2014*, 1724–1734.
4. Chollet, F. a kol. *Keras* (verzia 3). https://keras.io
5. Cressie, N., Wikle, C. K. (2011). *Statistics for Spatio-Temporal Data*. Hoboken: Wiley.
6. Dickey, D. A., Fuller, W. A. (1979). Distribution of the Estimators for Autoregressive Time Series
   with a Unit Root. *Journal of the American Statistical Association*, 74(366), 427–431.
7. Diebold, F. X., Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business &
   Economic Statistics*, 13(3), 253–263.
8. Donahue, J., Hendricks, L. A., Guadarrama, S., Rohrbach, M., Venugopalan, S., Saenko, K., Darrell, T.
   (2015). Long-term Recurrent Convolutional Networks for Visual Recognition and Description. In
   *Proceedings of CVPR 2015*, 2625–2634.
9. Harvey, D., Leybourne, S., Newbold, P. (1997). Testing the equality of prediction mean squared
   errors. *International Journal of Forecasting*, 13(2), 281–291.
10. Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8),
    1735–1780.
11. Huber, P. J. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical
    Statistics*, 35(1), 73–101.
12. Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. In *Proceedings of
    ICLR 2015*.
13. Kipf, T. N., Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks.
    In *Proceedings of ICLR 2017*.
14. Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations.
    *The Annals of Statistics*, 17(3), 1217–1241.
15. Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., Shin, Y. (1992). Testing the null hypothesis of
    stationarity against the alternative of a unit root. *Journal of Econometrics*, 54(1–3), 159–178.
16. Mantel, N. (1967). The Detection of Disease Clustering and a Generalized Regression Approach.
    *Cancer Research*, 27(2), 209–220.
17. Moosavi, S., Samavatian, M. H., Nandi, A., Parthasarathy, S., Ramnath, R. (2019). Short and
    Long-term Pattern Discovery Over Large-Scale Geo-Spatiotemporal Data. In *Proceedings of the 25th
    ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2905–2913.
18. Moran, P. A. P. (1950). Notes on Continuous Stochastic Phenomena. *Biometrika*, 37(1/2), 17–23.
19. Newey, W. K., West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and
    Autocorrelation Consistent Covariance Matrix. *Econometrica*, 55(3), 703–708.
20. Paszke, A. a kol. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library.
    In *Advances in Neural Information Processing Systems 32*, 8024–8035.
21. Rozemberczki, B. a kol. (2021). PyTorch Geometric Temporal: Spatiotemporal Signal Processing with
    Neural Machine Learning Models. In *Proceedings of the 30th ACM International Conference on
    Information & Knowledge Management (CIKM '21)*, 4564–4573.
22. Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K., Woo, W.-C. (2015). Convolutional LSTM
    Network: A Machine Learning Approach for Precipitation Nowcasting. In *Advances in Neural
    Information Processing Systems 28*, 802–810.
23. Zhao, L., Song, Y., Zhang, C., Liu, Y., Wang, P., Lin, T., Deng, M., Li, H. (2020). T-GCN:
    A Temporal Graph Convolutional Network for Traffic Prediction. *IEEE Transactions on Intelligent
    Transportation Systems*, 21(9), 3848–3858.
24. Prednášky predmetu ACPD, Technická univerzita v Košiciach, akademický rok 2026/2027 (v texte
    odkazy na prednášky 04, 06 a 07).
