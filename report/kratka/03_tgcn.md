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
