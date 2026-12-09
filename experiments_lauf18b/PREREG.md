# PREREG Lauf 18b — "echte Mischwelt, mit δ" (Cloud, Warteschlangenpunkt 0, 2026-12-05)

Welt B (Laplace factors: scale, bg im Bild abgeschnitten Laplace, b = 0.1 × Bereich) und Messung wie Lauf 18 (C-003 v3), aber der Predictor bekommt δ = (phys2 − phys)/(hi − lo) — transformation-conditioned predictor.

Design: Bedingungen delta_matched (mixed prior) und delta_uniform (uniform prior), Seeds 0–4, 5.600 Schritte, 10 Läufe, Ordner experiments_lauf18b/, results_v18b.

Manipulations-Check: phys Exzess-Kurtosis scale und bg ≥ 1.0 (theoretisch 1.35), sonst ungültig.

Maß: mcc_rank (|Spearman| gegen phys, beste Zuordnung, Mittel über 5 factors).

Primärer Test: mcc_rank delta_matched gegen delta_uniform, exakter zweiseitiger Permutationstest 5 gegen 5, α = 0.05.

Ausgänge (wie experiments_lauf18/PREREG.md):
- A: delta_matched > delta_uniform mit p ≤ 0.05 → mit δ bringt Passen zur echten factor distribution etwas in Welt B.
- B: nicht signifikant → auch mit δ kein Passen-Vorteil in Welt B.
- C: andere Muster → beschreibend berichten.

Sekundär (beschreibend): rank je Faktor (scale, bg), Kurtosis je Achse, h_mlp_r2_pos_x/pos_y, mcc_phys_pearson. Alle 10 Läufe werden berichtet, kein Abbruch wegen Zwischenständen.
