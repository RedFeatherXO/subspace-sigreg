# ERGEBNIS Teil A Zeilen-Chirurgie (ERGAENZUNG3_AUTOR_ZEILEN_CHIRURGIE, 20:04)
Eval-only, CPU (4 Threads), read-only ckpt (v9_10k delta_matched s0), N=8000 mixed. PREREG_TEIL_A.md vor Start.

## Befunde
- Basis: h_lin_posy 0.109, z_lin_posy 0.009, fac_head-pos-Zeile 0.001
- W-Antwort der 5 fac_head-Zeilen auf pos_y-Leserichtung v in h: alle |.| <= 0.0022 (~0 — erwartet unter der Regel)
- pos_y-Richtung in h: corr(h@v, pos_y) = 0.326
- **Angehaengte OLS-Zeile (pos_y ~ h): lin_r2 = 0.197** — Nullmodelle: random row 0.0, shuffled W-Zeilen 0.0, originale pos-Zeile 0.0

## PREREG-Entscheid: NEIN (Kriterium war ~0.5 auf h-Sonden-Niveau)
Die angehaengte optimale Zeile erreicht nur R² 0.197, nicht ~0.5. ABER: 0.197 >> 0 (Nullmodelle) und > rohes h_lin (0.109) — pos_y ist in h als einzelne Richtung vorhanden, aber schwaecher/anders strukturiert als die Top-5-PCA-Sonde aus Lauf 10 (0.54) suggerierte. Der h-Befund relativiert sich: pos in h vorhanden (R²~0.2 single-direction), in z und im fac_head annulliert (~0). H2 (alles Nötige in h, nur Zeilenauswahl blockiert) wird durch 0.197 nicht im vollen Umfang gestützt, aber die Richtung bestätigt: Der fac_head blockiert pos (W·v ≈ 0), die Information sitzt in h.

Teil B (Alpha-Blend/Zeilen-Tausch) nach Skalierungsnacht mit Kontrollarm.
