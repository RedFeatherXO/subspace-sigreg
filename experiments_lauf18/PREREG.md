# PREREG Lauf 18, Fassung 3: Passen oder Mischen? (Cloud, 2026-12-05 17:50)

Ersetzt Fassung 1 und 2. Anlass: Neuauswertung von Lauf 6/14. Der Vorsprung von passend (2 Laplace- + 3 gleich-Achsen) bleibt auch rangbasiert gegen die Bild-Faktoren bestehen (0.373 gegen 0.289, p = 0.016). Die Bilder in Lauf 6 sind aber gleichverteilt. Der Vorsprung kann also nicht vom Passen zur echten Verteilung kommen.

Frage: Bringt das Passen der Zielform zur echten Verteilung etwas über die bloße Mischung der Formen hinaus? Und gibt es den Vorsprung auch ohne δ?

Design: Welt A (Bild gleichverteilt, mixed_data.py) und Welt B (scale und bg im Bild abgeschnitten Laplace, b = 0.1 x Bereich). Predictor bekommt Nullen statt δ. 5600 Schritte. A_passend, A_gleich, B_passend, B_gleich mit Seeds 0-4; B_keine mit Seeds 0-2.

Manipulations-Check: Welt B Exzess-Kurtosis phys scale und bg >= 1.0 (theoretisch 1.35 für Laplace mit b = 0.1 x Bereich, abgeschnitten bei +-5b; Korrektur 18:05, vor jedem Lauf); Welt A alle Faktoren etwa -1.2. Sonst ungültig.

Maß: mcc_rank (|Spearman| gegen phys, beste Zuordnung, Mittel über 5 Faktoren).

Primärer Test 1 (Welt B): B_passend gegen B_gleich, 5 gegen 5, exakter zweiseitiger Permutationstest, alpha = 0.05.
Primärer Test 2 (Passen gegen Mischen): Interaktion = (B_passend - B_gleich) - (A_passend - A_gleich). Permutationstest: Regel-Label innerhalb jeder Welt getrennt vertauschen (252 x 252 Kombinationen), zweiseitig, alpha = 0.05.

Ausgänge:
- I: Interaktion > 0 mit p <= 0.05 -> Passen zur echten Verteilung bringt zusätzlich etwas.
- II: Interaktion nicht signifikant, aber passend > gleich in beiden Welten (je p <= 0.05) -> der Vorteil kommt vom Mischen der Formen, nicht vom Passen.
- III: passend nicht besser als gleich in Welt B (p > 0.05) -> ohne δ kein Vorsprung nachgewiesen.
- Andere Muster werden beschreibend berichtet.

Sekundär (beschreibend): B_keine gegen B_gleich; rank je Faktor (besonders scale und bg); Kurtosis je Achse; h_posy, h_posx. Welt A zusätzlich mit mcc_lat_pearson, gepaart je Seed mit Lauf 6 (mit δ).

Alle 23 Läufe werden berichtet. Kein Abbruch wegen Zwischenständen.
