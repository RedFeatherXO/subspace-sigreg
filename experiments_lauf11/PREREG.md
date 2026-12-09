# PREREG Lauf 11 (ideenmotor [NEXT] lauf11_pos_preserve_pilot, 18:24)

## Frage (abgeleitet aus Lauf-10-Posthoc)
Lauf 10 zeigte: pos_y in h als PCA-Achse ~0.5 seed-stabil, in z vollstaendig weg -> Verdraengung h->z.
Wenn die matched-Regel die pos-Achsen NICHT im Unterraum haelt (fac head nur scale/hue/bg, pos_x/pos_y frei in z),
bleibt pos_y dann in z (full_posy / h_posy steigen)?

## Design
- 2 conds: delta_matched (volle matched-Regel, Kontrolle) vs delta_matched_posfree (pos-Achsen aus der Regel raus)
- 2 Seeds (0,1), 4000 steps, mixed Shapes 32px, AMP, lam=0.05, reg ab step 0 (Sweep-Beste)
- out experiments_lauf11/results_v11_pilot/

## Kriterien (vorher festgelegt)
1. Entscheidend: full_posy (linear-R2 pos_y auf vollem z) und h_mlp_r2_pos_y — posfree > matched voll, ueber 2 Seeds konsistent?
2. Kontrolle: sub_mcc darf bei posfree nicht einbrechen (< 0.25 = Regel verliert zu viel).
3. Negativ (posfree nicht besser) -> [PAUSE] bis nach Skalierung 20:00.
