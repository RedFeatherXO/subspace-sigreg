# PREREG Lauf 9 (ideenmotor [NEXT] lauf9_mixed_matched_10k_pilot, 15:50)

## Frage
Uebertraegt sich das erfolgreiche 10k-Regime (Lauf 5: h_posy 0.996 auf uniform Shapes) auf mixed Shapes mit matched-Regel (lam=0.05, reg ab step 0 — beste Lauf-8-Sweep-Config)?

## Design
- mixed_vit.py, cond delta_matched, steps 10000, seeds 0 1 2, AMP, 32px ViT-small, out experiments_lauf9/results_v9_10k/
- Vergleichsanker: Lauf 6 night matched @5600 mcc 0.336; Lauf 5 @10k h_posy 0.996 (uniform); Lauf 8 Sweep @2k negativ.

## Kriterien (vorher festgelegt)
1. Entscheidend: h_mlp_r2_pos_y (und full_posy falls verfuegbar) gemittelt ueber 3 Seeds — positiv und seed-stabil?
2. sub_mcc vs 0.336 (Lauf 6) — matched-Regel nicht schlechter?
3. kurt_axes (Laplace-Ziel +3), dep.
4. Negativresultat (auch @10k mixed kein pos_y in h) wird dokumentiert -> naechster Schritt Posthoc auf delta-Backbone (Stufe 2), nicht mehr Training.
