# ERGEBNIS Lauf 22 (Original-Idee) — Cloud, 07.12. 04:00. 25/25 Runs, 5 Seeds je Arm.
Daten: experiments_lauf22/posthoc/*.csv. Tests: exakter Vorzeichen-Permutationstest gepaart nach Seed (32 Perm., einseitig).

| Arm | MCC Unterraum | CIFAR h | Kurtosis Unterraum |
|---|---|---|---|
| baseline | 0.139 | 0.636 | +0.13 |
| split_free | 0.205 | 0.634 | +4.2 (1.8-8.1) |
| split_uniform | 0.120 | 0.579 | -1.11 |
| split_laplace | 0.138 | 0.588 | +1.33 |
| split_uniform_all | 0.142 | 0.575 | -1.32 |

- P1 Regel greift: uniform ja (-1.11, Ziel ~-1.2); laplace nur teilweise (+1.33 statt ~+3).
- P2 NICHT erfüllt: split_uniform < baseline (1/5 Seeds, p=0.94) und < split_free (0/5, p=1.0).
- P3 NICHT erfüllt: CIFAR-h split_uniform -5.7 Punkte (min -6.7), alle Regel-Arme -4.7 bis -6.0 (p=0.031). Erlaubt: -3.
- P4 formal erfüllt: SI split_uniform 1.7-2.7 (alle 5 Seeds >1, SI_S >1), > uniform_all und > baseline je 5/5, p=0.031.
  ABER Robustheit: (a) Der vorab festgelegte lineare Leser bricht bei jeder Läsion zusammen (Shapes-R² fällt um 3-5, auch bei Zufallsausschnitten) -> Kollinearität von z, das Maß ist instabil. (b) MLP-Leser: SI_S split_uniform 0.93 (<1), baseline 1.15. (c) Leser neu trainiert ohne die Dimensionen: Verlust Unterraum 0.004 R², Zufall 0.003 -> keine exklusive Information im Unterraum, alles redundant.
  Lesart: Der lineare Leser stützt sich im split_uniform-Modell stärker auf den Unterraum; gespeichert ist die Information aber auch überall sonst. Kein Areal im Sinne exklusiver Zuständigkeit.
- split_free (eigener Bereich ohne Regel): einziger Arm mit MCC-Gewinn (+0.066, 5/5, p=0.031) ohne CIFAR-Verlust (-0.2 Punkte, n.s.). Aber SI 0.09: Abschalten schadet Shapes kaum -> Gewinn = besser sortierte Kopie, kein Areal.
- Nebenbefund: Unterraum (MLP) liest hue/bg 0.96-0.98 und scale 0.24-0.39, Rest liest dasselbe (0.98/0.99, scale 0.45-0.50). pos_y im Rest: baseline 0.25, split_uniform -0.02 (Regel entfernt pos_y).
Fazit: Die Original-Idee (Regel nur für einen Datentyp -> Spezialität) trägt in diesem Aufbau nicht. Abtrennung allein (split_free) verbessert die Sortierung leicht und kostenlos, erzeugt aber keine exklusive Zuständigkeit.
