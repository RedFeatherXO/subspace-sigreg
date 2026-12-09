# Korrektur zum FAZIT (Cloud, 2026-12-05 17:35) - gilt vor den Aussagen in FAZIT.md

Nachtrag 18:25 (Begriffe nach BEGRIFFE.md): Punkt 1 nutzt die alte Messung (Pearson-MCC gegen Labels). In Lauf 6 bis 16 sind die gerenderten Faktoren uniform; nur die Labels waren Laplace-transformiert. Mit Spearman-MCC gegen die gerenderten Faktoren gilt: mixed prior 0.373 gegen uniform prior 0.289 (5 gegen 5 Seeds, p = 0.016). Der Vorteil bleibt, kommt aber nicht vom Passen: der mixed prior war dort mismatched. Ob Passen oder Mischen wirkt, prüft Lauf 18.

Geprüft mit exakten zweiseitigen Permutationstests auf den Einzel-Seeds aus den results.json (gerechnet mit Claude Science auf des Autors Rechner).

1. Rangfolge (Mischwelt, mit δ, 5600 Schritte): passend 0.336 ± 0.036 (n=5) > gleich 0.266 ± 0.023 (n=5), p = 0.016; > alles-Laplace 0.243 ± 0.026 (n=5), p = 0.008; > Gauss 0.268 ± 0.008 (n=3), p = 0.054. Gauss gegen gleich: Differenz 0.002, p = 0.91. Richtig ist "passend > alle anderen", nicht "passend > Gauss > gleich". Die zwei Gauss-Pilot-Seeds liefen nur 2000 Schritte und gehören nicht in den 5600er-Vergleich.
2. Alle passend-Vergleiche auf Bildern liefen mit δ. δ sind die echten Faktoränderungen, also schwache Überwachung. Ohne δ ist "passend > gleich" auf Bildern nicht getestet (-> Lauf 18).
3. Lauf 7 (dSprites) vergleicht δ mit kein δ (p = 0.008). Er bestätigt den δ-Effekt, nicht die Verteilungsregel.
4. Lauf 16 ist eine exakte Wiederholung von Lauf 6 s0/s1 (gleiche Seeds, gleiche 5600 Schritte, bitgleiche Werte). Kein Replikationsbeleg und kein Langlauf. Nebenbefund: Die Läufe sind exakt reproduzierbar.
5. pos_x ≈ 0 ist nicht durch Spiegelung erklärt. Ab Lauf 4 werden beide Ansichten ohne Flip aus den Faktoren gerendert. Supervised liest pos_x mit 0.99, DINOv2 mit 0.97, der dSprites-δ-Arm erreichte bis 0.86. Ursache offen (-> Lauf 19 in der Warteschlange).
6. Bei n = 3 ist das kleinste erreichbare p (exakt, zweiseitig) 0.10, bei n = 2 0.33. "seed-stabil" bei n <= 3 ist eine Richtung, kein Beleg (Lauf 4, Skala, Sprosse 2).
7. Absolutwerte: sub_mcc mittelt über alle 5 Faktoren; pos_x und pos_y sind in z praktisch 0, die Sortierung betrifft nur Größe, Farbton und Hintergrund. dep 0.8-0.99, Laplace-Kurtosis +1.4 bis +2.2 (Ziel +3). Statt "These robust bestätigt" gilt: Passende Zielform sortiert mit δ moderat besser; ohne δ offen; sie kostet Position und rund 0.1 CIFAR-Probe.
8. Sprosse 2: Der vorregistrierte Verlauf über 10k-40k wurde nicht gemessen (Checkpoint-Leiter erst nach dem Lauf). Der Befund ist ein Endpunkt-Vergleich (4k-Lauf gegen 40k-Lauf).
9. Position braucht Trainingslänge: Lauf 5 (z: 0.10 bei 5.6k -> 0.94 bei 10k), Sprosse 2 (h ohne δ: -0.1 bei 4k -> 0.93 bei 40k). "δ ist der Hebel" gilt nur für kurze Läufe.
