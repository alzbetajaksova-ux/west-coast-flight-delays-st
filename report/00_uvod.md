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
