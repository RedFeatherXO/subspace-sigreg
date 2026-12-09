# ERGEBNIS_LAUF15 (lauf15_tradeoff_pilot, 10:08) — gamma-Sweep auf pos-Achsen, 2 Seeds x 5600 steps, mixed

PREREG.md vor Start (Pareto h_posy vs mcc).

| gamma | mcc (mean±sd) | h_posy (mean) | full_posy |
|---|---|---|---|
| 0.0 (posfree) | 0.301 ± 0.056 | +0.001 | +0.019 |
| 0.3 | 0.253 ± 0.012 | −0.117 | +0.018 |
| 1.0 (matched voll) | 0.324 ± 0.005 | −0.168 | +0.017 |

## PREREG-Entscheid
- **Kein Pareto-Gewinn**: mcc steigt monoton mit gamma (0.30 -> 0.32), h_posy faellt monoton (0.0 -> -0.17). Kein gamma mit hohem h_posy UND hohem mcc — Trade-off ist scharf, nicht loesbar durch gamma allein.
- full_posy ~0.02 ueberall (pos nie in z, egal gamma) — konsistent mit lauf8-14.
- h_posy @5600 negativ ueberall (pos braucht laengeres Fenster; vgl. delta_only lauf14 @4k +0.31/+0.52, Sprosse2 baseline @40k +0.93).

## Fazit
gamma-Steuerung der pos-Achsen bringt keinen pos-Gewinn bei mcc — pos-Rettung ueber Regel-Gewichtung ausgeschlossen. Naechster Schritt lt. ideenmotor/FAZIT: Auswertung/Fazit; Teil B nur auf des Autors Freigabe.
