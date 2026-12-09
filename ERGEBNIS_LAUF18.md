# ERGEBNIS LAUF 18 — "Passen oder Mischen? ohne δ" (unconditioned predictor), 5.600 Steps

Begriffe nach BEGRIFFE.md. Bedingungen als "factors + prior". PREREG: experiments_lauf18/PREREG.md (Fassung 3). 23/23 Läufe, GPU-Smoke bestanden, 0 Tracebacks.

## Design

- Welt A = uniform factors (Bild gleichverteilt); Welt B = Laplace factors (scale, bg im Bild abgeschnitten Laplace, b = 0.1 × Bereich; phys Exzess-Kurtosis scale/bg = +1.30/+1.26 ≥ 1.0 — Manipulations-Check bestanden).
- Predictor bekommt Nullen statt δ (unconditioned predictor).
- 5 Seeds (0–4), B_keine nur Seeds 0–2.

## Primärmaß mcc_rank (Spearman-MCC gegen phys, Mittel über Seeds)

| factors + prior | Seeds | mcc_rank Mittel |
|---|---|---|
| uniform factors + mixed prior (A_passend) | 0–4 | **0.372** |
| uniform factors + uniform prior (A_gleich) | 0–4 | 0.315 |
| Laplace factors + mixed prior (B_passend) | 0–4 | 0.255 |
| Laplace factors + uniform prior (B_gleich) | 0–4 | 0.240 |
| Laplace factors + no prior (B_keine) | 0–2 | 0.140 |

## Preregistrierte Tests (exakter Permutationstest, zweiseitig, α = 0.05)

- **Test 1 (Welt B):** B_passend − B_gleich = +0.015, p = 0.492 → **nicht signifikant**.
- **Test 2 (Interaktion Passen×Welt):** (B_passend − B_gleich) − (A_passend − A_gleich) = −0.042, p = 0.236 → nicht signifikant.
- Welt A passend − gleich = +0.057, p = 0.048 (knapp signifikant).
- Sekundär: B_keine − B_gleich = −0.100, p = 0.018 (no prior deutlich schlechter — Kollaps: Kurtosis je Achse +67…+120).

**Ausgang III bestätigt:** Ohne δ bringt das Passen der target distribution zur echten factor distribution in Welt B nichts (p = 0.49). Der Misch-Vorteil (mixed vs uniform prior) bleibt nur in Welt A knapp signifikant — in Welt B nicht. Ohne jeglichen prior auf dem factor subspace kollabiert das Modell (B_keine).

## Sekundär (beschreibend)

- **pos wird ohne δ nicht gelernt:** rank_per_factor pos_x/pos_y ≈ 0.01–0.06 in allen Bedingungen; MLP probe R² pos_y ≈ −0.23…+0.13 (≈ 0), pos_x ≈ −0.36…−0.09. Ohne δ-Pfad landen die Positions-Faktoren nirgends.
- In Welt B landet die Laplace-Form auf zwei Achsen (Kurtosis +0.7…+1.5 auf Achse 0 und 4 bei B_passend), aber scale korreliert nicht mit seiner Achse (rank ≈ 0.02–0.04); bg und hue schon (0.5–0.8).
- mcc_rank ≈ mcc_phys_pearson in allen Läufen (Rang vs Pearson gleichauf).
