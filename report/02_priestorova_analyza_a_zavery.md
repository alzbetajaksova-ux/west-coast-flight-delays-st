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
