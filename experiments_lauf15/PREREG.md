# PREREG Lauf 15 (ideenmotor [NEXT] lauf15_tradeoff_pilot, 08:41)

## Frage
Trade-off pos-in-h vs mcc: delta_only (keine Regel) h_posy +0.31/+0.52 (lauf14), aber mcc niedrig; volle Regel verdraengt pos (Sprosse2: baseline h_posy +0.93 vs split_uniform +0.44/-0.00). Gibt es gamma auf den pos-Achsen mit hohem h_posy UND mcc-Vorsprung?

## Design
- gamma in {0.0, 0.3, 1.0} (0=posfree, 1=matched voll) x 2 Seeds x 5600 steps, mixed Shapes 32px AMP, lam=0.05
- pos-Achsen (idx 1,2) bekommen gamma * axis_reg(uniform); andere Achsen matched wie lauf6
- out experiments_lauf15/results_v15_pilot/

## Kriterien (Pareto, 2 Seeds)
1. h_mlp_r2_pos_y und sub_mcc je gamma — Pareto-Front: gamma mit h_posy deutlich hoeher als gamma=1 UND mcc nahe gamma=1?
2. Spektral-Regel-Pilot SKIP (preregistriert negativ: LEAKAGE_MATRIX — pos-Band existiert nicht in z).
3. Teil B/Alpha-Blend ohne des Autors Freigabe nicht anfassen.
