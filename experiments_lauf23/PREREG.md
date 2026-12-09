# PREREG Lauf 23: Hilft Ordnung bei gleicher Information? (Cloud, 2026-12-07 00:45, vor jeder Messung)

## Frage (Autor)
Wir haben nie ein wirklich geordnetes z gemessen. Hilft erreichte Ordnung einem Leser, wenn die Information gleich bleibt?

## Daten
Lauf-22-Checkpoints (ckpt_5600.pt), alle 5 Arme x 5 Seeds. Kein Training, nur CPU. Erst starten, wenn Lauf 22 fertig ist (25/25) und die Lauf-22-Auswertung steht.
Shapes-Bilder aus jepa_subspace.data, Welt wie im Training. Drei getrennte Teilmengen: ALIGN (n=4000), TRAIN-Pool, TEST (n=2000).

## Leser (alle linear, Ridge, alpha per CV im Trainingsset)
1. z_raw: z wie es ist (256 Dim.).
2. z_ica: FastICA auf z (ALIGN-Bilder, OHNE Labels, 32 Komponenten nach PCA-Whitening). Ordnung ohne Labels.
3. z_gt: Ausrichtung per Ground-Truth, angelernt NUR auf ALIGN (Regression z -> 5 Faktoren, dann die 5 Richtungen als Achsen). Obergrenze; nutzt Labels, daher nicht "fair", nur Referenz.
4. h: Backbone-Ausgang als Vergleich.
Für z_ica: je Faktor wird die beste EINE Komponente auf ALIGN gewählt (ohne TEST zu sehen), Leser darauf = "1-Achsen-Leser"; zusätzlich voller Leser auf allen 32 Komponenten.

## Aufgaben
A. Einzelfaktoren (scale, pos_x, pos_y, hue, bg), n_train = 20, 50, 200, je 20 Ziehungen.
B. Kombinationen, die ALIGN nie gesehen hat: Summe und Produkt zweier Faktoren (z. B. scale*hue), n = 20, 50, 200.
C. Unbekannte Wertebereiche: TRAIN nur aus unterer Hälfte eines Faktors, TEST aus oberer Hälfte (Extrapolation).
Maß: R² auf TEST, auf 0 abgeschnitten für Mittelwerte; Rohwerte bleiben in der CSV.

## Vorhersagen und Ausgänge
- H1 (Ordnung ohne Labels hilft bei wenigen Labels): z_ica (1-Achsen-Leser) > z_raw bei n=20 in Aufgabe A, gepaart über Seeds, exakter Vorzeichen-/Permutationstest, alpha 0.05.
- H2 (Ordnung hilft bei Neuem): z_gt bzw. z_ica > z_raw in B oder C.
- Erwartung laut Theorie: bei n=200 kein Unterschied zwischen z_raw und gedrehten Varianten (Drehung ändert keine Information für lineare Leser). Ein Unterschied bei n=200 wäre ein Hinweis auf einen Fehler oder auf nichtlineare Effekte (Whitening/PCA-Kürzung).
- Ausgang A: H1 ja -> Ordnung ist ohne Labels auffindbar und hilft bei wenigen Labels.
- Ausgang B: nur z_gt hilft -> Ordnung würde helfen, ist aber ohne Labels nicht auffindbar.
- Ausgang C: nichts hilft, auch z_gt nicht -> Ordnung bringt in diesem Aufbau keinen Nutzen über die Information hinaus.
Kein Ergebnis gilt, wenn h oder z_raw bei n=200 für hue/bg unter R² 0.5 liegen (Messung kaputt).

## Aufgabe D: Frequenz-Markierung (ergänzt 01:05, vor jeder Messung, Autor freigegeben)
- Sweep N=1024 Bilder. Alle 5 Faktoren schwingen gleichzeitig, jeder mit eigener ganzzahliger Frequenz: scale 7, pos_x 11, pos_y 13, hue 17, bg 23 (Grund- und 2./3. Oberschwingungen kollidieren nicht bis 3f; Kollisionen werden im Code geprüft). Form fest; 8 Wiederholungen mit verschiedener Form/Startphase. Hann-Fenster.
- Gemessen auf: z (alle Dim.), h (alle Dim.), Schubladen (fac-Zeilen, falls vorhanden), z_ica-Komponenten (aus Aufgabe 2), z_gt-Achsen.
- Maß je Dimension d und Faktor k: Leistung bei f_k, 2f_k, 3f_k geteilt durch Median der Nachbar-Bins (±5, ohne Zielbins) = SNR.
- Schwelle: 99. Perzentil des SNR aus zwei Nullmodellen (gleiche Bilder mit zeitlich gemischter Reihenfolge; untrainiertes Netz). "Reagiert" = SNR über Schwelle in >= 6 von 8 Wiederholungen.
- Ausgaben: Karte Dimension x Faktor (Grund/Ober), Anteil reagierender Dim. je Faktor, Spezifität je Dim. (Anteil der Leistung auf dem stärksten Faktor).
- H3: Mindestens eine z_ica-Komponente je Faktor ist spezifisch (>= 70 % der Leistung auf einem Faktor) häufiger als bei zufälligen Drehungen von z (100 Drehungen, exakter Vergleich). Ja -> Ordnung ohne Labels auffindbar.
- H4: scale zeigt in z oder h Oberschwingungs-Leistung über der Schwelle, auch wo die Grundfrequenz fehlt -> scale ist nichtlinear kodiert.
- Kontrolle: Frühere Befunde (Lauf 8: viele Dim. reagieren, Zufallsdrehung erhält Peaks) sollen sich reproduzieren; sonst Messung prüfen.

## Wer
Cloud rechnet selbst (CPU, Claude Science). CC3 muss nichts tun außer: keine neuen GPU-Jobs ohne Befehl.
