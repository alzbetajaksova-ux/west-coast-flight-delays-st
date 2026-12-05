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
