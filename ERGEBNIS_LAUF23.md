# ERGEBNIS Lauf 23 (Hilft Ordnung? + Frequenz-Markierung) — Cloud, 07.12. 04:00. Lauf-22-ckpts, 25 Modelle, nur CPU.
Daten: experiments_lauf23/results/*.csv, Code experiments_lauf23/night_analysis.py. R² auf 0 abgeschnitten (Aufg. A/B).
Abweichung vom PREREG: CV-Ridge mit effizientem LOO statt 5-fach (Rechenzeit); B nur 5 Ziehungen.

Aufgabe A (Einzelfaktoren, Mittel über 25 Modelle):
| n | z_raw | z_ica (32) | z_ica 1 Achse | z_gt (Labels, Obergrenze) | h |
|---|---|---|---|---|---|
| 20 | 0.107 | 0.099 | 0.020 | 0.454 | 0.262 |
| 50 | 0.257 | 0.213 | 0.034 | 0.498 | 0.371 |
| 200 | 0.391 | 0.315 | 0.048 | 0.517 | 0.564 |
- H1 NEIN: ICA-1-Achse < z_raw in 25/25 Modellen (-0.087). ICA findet keine Faktor-Achsen.
- z_gt > z_raw in jedem Arm 5/5 (p=0.031): hue/bg bei 20 Labels 0.98 statt 0.26. -> Ausgang B: Ordnung würde bei wenigen Labels stark helfen, ist aber ohne Labels nicht auffindbar.
- h > z_raw in jedem Arm 5/5 (p=0.031).
- B (Summen): z_gt vorn bei wenigen Labels (0.39 vs 0.04 bei n=20), bei n=200 gleich (0.51 vs h 0.52). Produkte: linear für alle ~0 (erwartet).
- C (Extrapolation): R² stark negativ für alle Leser; nicht aussagekräftig (z_gt sah bei der Ausrichtung den vollen Wertebereich).
Aufgabe D (Frequenz-Markierung):
- Vorab-Schwelle (max. der Nullmodelle) = SNR 6505, weil das UNTRAINIERTE Netz selbst stark auf hue/bg reagiert (Pixeländerung). Ergebnis damit: nichts reagiert. Nullmodell "untrainiert" ist für FFT ungeeignet.
- Post hoc (nur Zeitreihen-Mischung als Null, SNR 10): z reagiert auf bg 42 %, hue 27 %, pos_x 7 %, scale 6 %, pos_y 1 % der Dim.; untrainiert: bg 90 %, hue 51 %. Reaktion != gelernt.
- H3 NEIN: ICA-Komponenten nicht spezifischer als zufällige Drehungen (p 0.28-1.0).
- H4 NEIN: scale zeigt keine Oberschwingungen (0-1 Dim.).
- Nebenbefund pos_x: viele Dim. schwingen bei 2f/3f (auch untrainiert). Linear: in h pos_x R² 0.00, |pos_x| 0.16-0.19 (untrainiert 0.01); pos_y 0.83. Vermutung: h speichert pos_x spiegelsymmetrisch (Abstand zur Mitte), wahrscheinlich durch die horizontale Spiegelung in der CIFAR-Augmentierung. Erklärt das alte pos_x-Rätsel (Lauf 19 in der Warteschlange) möglicherweise ohne neuen Lauf.
