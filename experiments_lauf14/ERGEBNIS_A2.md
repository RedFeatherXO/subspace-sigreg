# ERGEBNIS_A2 (Sonden-Konsistenz, KORREKTUR_AUTOR_A2_SONDEN, 00:26) — CPU, eval-only, v9 3 Seeds

Einheitliches Protokoll (gleiche Daten, gleicher 75/25-Split): OLS-roh h, OLS auf PCA-5 (PCA NUR auf Train-Split gefittet), MLP mit Early Stopping, Nullmodelle (Shuffle, untrainiert).

| seed | OLS roh | OLS PCA5 (train-fit) | MLP ES | null shuffle | null untrained |
|---|---|---|---|---|---|
| s0 | 0.109 | 0.001 | -0.003 | 0.011 | 0.011 |
| s1 | 0.128 | 0.001 | -0.006 | 0.017 | 0.011 |
| s2 | 0.253 | 0.001 | -0.002 | 0.019 | 0.011 |

## Befund (neutrale Erwartung geprueft)
- **Divergierender Befund bestätigt**: Die Leser konvergieren NICHT. Lauf-10-PCA-5-Wert 0.54 war Protokoll-Artefakt (PCA auf vollem Eval-Satz gefittet = Leakage). Korrekt gemessen: PCA5 ~0.001, MLP ~0, nur OLS-roh schwach (0.11–0.25).
- pos_y in h (mixed, v9) ist damit deutlich schwaecher als "0.5 aus h" — Doku-Regel greift: keine 0.5-Behauptung. pos in h bestenfalls schwach (OLS 0.1–0.25), in z ~0.
- Nullmodelle ~0.01 — OLS-roh traegt echtes, schwaches Signal.
