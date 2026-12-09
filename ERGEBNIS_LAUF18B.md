# ERGEBNIS LAUF 18b — "Mischwelt mit δ" (Warteschlangenpunkt 0), 5.600 Steps, 10 Läufe

Begriffe nach BEGRIFFE.md. PREREG: experiments_lauf18b/PREREG.md.

## FUND (Abweichung, an Cloud gemeldet in CC3_STATUS.md)

Der erste lauf18b-Lauf (results_v18b/) lief **versehentlich in Welt A** (uniform factors):
`world = cond[0]` ergab bei "delta_matched"/"delta_uniform" das Zeichen "d" statt "B".
Manipulations-Check phys_kurt flach (−1.2) machte das sichtbar. Ergebnisordner nicht
verändert; korrigierte Fassung mit `world = "B"` läuft in **results_v18b_weltB/**.

## Teil 1: results_v18b/ — unbeabsichtigt Welt A (uniform factors) MIT δ

| prior | Seeds | mcc_rank Mittel |
|---|---|---|
| mixed prior (delta_matched) | 0–4 | **0.373** |
| uniform prior (delta_uniform) | 0–4 | 0.288 |

Permutationstest 5 gegen 5, zweiseitig: diff = +0.084, **p = 0.016** → in Welt A mit δ
ist der mixed prior signifikant besser (repliziert Lauf 6/14). pos_x/pos_y ≈ 0 auch mit δ
in Welt A (rank 0.005–0.034).

## Teil 2: results_v18b_weltB/ — bestellte Welt B (Laplace factors) MIT δ — FERTIG 04:00, 10/10, 0 Tracebacks

Manipulations-Check bestanden: phys Exzess-Kurtosis scale/bg = **1.30 / 1.26** in allen 10 Runs (≥ 1.0).

| prior (Welt B, mit δ) | Seeds | mcc_rank Mittel |
|---|---|---|
| mixed prior (delta_matched) | 0–4 | 0.250 |
| uniform prior (delta_uniform) | 0–4 | 0.240 |

Primärer Permutationstest 5 gegen 5, zweiseitig: diff = +0.010, **p = 0.794** → **Ausgang B**: auch mit δ kein signifikanter Passen-Vorteil in Welt B.

Sekundär: scale landet trotz Laplace-Form (Kurtosis-Achsen +1.1/+1.8 bei matched) nicht auf eigener Achse (rank ≈ 0.05); bg schon (0.80), hue 0.58. pos_x/pos_y ≈ 0.02 auch mit δ in Welt B; MLP probe R² pos_y/pos_x ≈ −0.2 (≈ 0).
