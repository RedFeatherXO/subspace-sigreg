# PREREG Lauf 13 (ideenmotor [NEXT] lauf13_pos_wired_pilot, 21:54)

## Frage (letzte offene Thesen-Frage)
Ist pos überhaupt in z halbar, wenn es fest verdrahtet wird (sin/cos-Positions-Embedding als eigene z-Achsen, matched-Regel nur auf den gelernten fac-Teil)?
Anker: lauf8 Sweep negativ, lauf9 @10k negativ, lauf11 posfree negativ, lauf12: baseline pos in h (max 0.64), z_lin 0.02; split_uniform drückt pos aus h.

## Design
- mixed Shapes 32px AMP, lam=0.05, 2 Seeds x 4000 steps, z=64: dims 0..56 gelernt (projector), 57..58 = sin/cos pos (fest), 59..63 = fac_head (matched-Regel)
- out experiments_lauf13/results_v13_pilot/

## Abbruchkriterium (preregistriert)
- Sanity: full_posy (lin-R2 pos_y auf pos-Achsen) ~1 erwartet (Konstruktion).
- full_posy < 0.1 ueber 2 Seeds -> NEGATIV -> kein weiterer pos-Versuch, Fazit der These.
- Nebenkriterien: sub_mcc auf fac-Teil (Regel darf nicht kollabieren), h_mlp_r2_pos_y.
