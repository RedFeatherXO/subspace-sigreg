# ERGEBNIS_LAUF9 (ideenmotor [NEXT] lauf9_mixed_matched_10k_pilot)

Design: mixed_vit delta_matched, 10000 steps, seeds 0 1 2, AMP, lam=0.05 (BASE), reg ab step 0. PREREG.md vor Start.
Vergleichsanker: Lauf 6 night matched @5600 mcc 0.336; Lauf 5 @10k uniform h_posy 0.996; Lauf 8 Sweep @2k negativ.

| seed | steps | sub_mcc | h_pos_x | h_pos_y | dep? | kurt_axes | train_min |
|---|---|---|---|---|---|---|---|
| 0 | 10000 | 0.305 | -0.325 | -0.178 | - | [1.46, -1.16, -1.19, -1.21, 1.44] | 20.7 |
| 1 | 10000 | 0.316 | -0.334 | -0.120 | - | [2.0, -1.19, -1.2, -1.16, 1.65] | 20.3 |
| 2 | 10000 | 0.325 | -0.341 | +0.007 | - | [1.85, -1.22, -1.23, -1.18, 1.72] | 21.0 |

Mittel ueber 3 Seeds: h_posy -0.097 ± 0.095, mcc 0.315.

**PREREG-Entscheid: NEGATIV/offen** — h_posy nicht seed-stabil positiv (Kriterium > +0.3).
Positiv -> Skalierung 20:00 vorbereiten; Negativ -> Stufe 2 Posthoc auf eigenem delta-Backbone (laut PREREG).

