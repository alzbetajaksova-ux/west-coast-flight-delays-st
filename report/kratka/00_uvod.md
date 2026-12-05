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
