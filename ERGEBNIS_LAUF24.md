# ERGEBNIS Lauf 24 (pos_x-Rätsel) — Cloud, 07.12. 09:45. 3 Seeds je Arm, Referenz Lauf-22-baseline (5 Seeds).
Daten: experiments_lauf24/lauf24_eval.csv. h, Ridge, 6000/2000 Shapes; Invarianz-Index auf CIFAR-Testbildern.

| Arm (CIFAR-Spiegelung) | pos_x | abs(pos_x) | pos_y | abs(pos_y) | Invarianz links-rechts | Invarianz oben-unten | CIFAR h |
|---|---|---|---|---|---|---|---|
| horizontal (Referenz) | -0.01 | 0.16 | 0.83 | 0.20 | 0.996 | 0.65 | 0.636 |
| keine | 0.00 | 0.16 | 0.85 | 0.19 | 0.995 | 0.64 | 0.633 |
| vertikal | -0.01 | 0.19 | 0.01 | 0.28 | 0.995 | 0.994 | 0.605 |

- V1 NEIN: ohne Spiegelung bleibt pos_x bei 0 (3/3), die Links-rechts-Invarianz bleibt 0.995.
- V2 TEILWEISE: vertikale Spiegelung löscht pos_y (0.83 -> 0.01, MLP 0.96 -> -0.14, 3/3), abs(pos_y) > pos_y; pos_x erscheint aber NICHT.
- V3 TEILWEISE: vertikale Invarianz steigt in v auf 0.994; horizontale Invarianz sinkt in keinem Arm.
Ausgang laut PREREG: Hypothese "horizontale Augmentierungs-Spiegelung ist die Ursache" WIDERLEGT.
Befund: (1) Eine Spiegel-Augmentierung auf CIFAR löscht die Position der Formen entlang dieser Achse (kausal gezeigt für y). (2) Die Links-rechts-Invarianz entsteht auch ohne Spiegel-Augmentierung. Kandidat (nicht getestet): natürliche Bilder sind von sich aus links-rechts-symmetrisch (gespiegeltes Foto = plausibles Foto), oben-unten nicht.
Nebenwirkung: vertikale Spiegelung kostet CIFAR 3 Punkte.
Nächster sauberer Test (nicht gestartet): CIFAR um 90° gedreht trainieren (Symmetrieachse wird vertikal). Vorhersage, falls Kandidat stimmt: pos_x erscheint, pos_y verschwindet.
