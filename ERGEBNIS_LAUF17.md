# ERGEBNIS LAUF 17 — "Formbare Position" (formbar), 20.000 Steps, 3 Seeds

Begriffe nach BEGRIFFE.md. PREREG: experiments_lauf17/PREREG.md.

## MESSFEHLER (gültig für alle pos_y-Werte dieses Laufs)

v17_formbar.py hat pos_y gegen `latc[:,2]` statt gegen die physikalischen Faktoren
`phys[:,2]` gemessen — alle pos_y-Korrelationen (per_axis pos_y, z_lin_posy,
manip_pos_axis_corr) sind damit ungültig. Ebenfalls Designfehler: die zweite View
zieht pos_y unabhängig. **Keine Schlussfolgerung zu pos_y aus diesem Lauf.**
kurt_pos_axis und sub_mcc (gegen phys) bleiben gültig.

## Tabelle je Seed

| cond | seed | sub_mcc | scale | pos_x | pos_y* | hue | bg | kurt_pos_axis | h_mlp_r2_pos_y | z_lin_posy* | manip_pos* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| formbar_matched | 0 | 0.288 | 0.573 | 0.028 | 0.006 | 0.498 | 0.342 | +1.4 | -0.280 | 0.015 | 0.006 |
| formbar_matched | 1 | 0.223 | 0.336 | 0.027 | 0.022 | 0.513 | 0.276 | +1.7 | -0.295 | 0.017 | 0.022 |
| formbar_matched | 2 | 0.259 | 0.474 | 0.027 | 0.023 | 0.420 | 0.364 | +2.3 | -0.364 | 0.015 | 0.023 |
| formbar_only | 0 | 0.130 | 0.095 | 0.025 | 0.026 | 0.223 | 0.289 | +80.6 | -0.225 | 0.014 | 0.026 |
| formbar_only | 1 | 0.131 | 0.121 | 0.036 | 0.028 | 0.216 | 0.271 | +77.0 | -0.150 | 0.016 | 0.028 |
| formbar_only | 2 | 0.119 | 0.042 | 0.035 | 0.029 | 0.214 | 0.289 | +80.9 | -0.243 | 0.017 | 0.029 |
| formbar_uniform | 0 | 0.314 | 0.543 | 0.037 | 0.021 | 0.642 | 0.368 | -1.2 | -0.271 | 0.018 | 0.021 |
| formbar_uniform | 1 | 0.237 | 0.421 | 0.048 | 0.025 | 0.359 | 0.383 | -1.2 | -0.329 | 0.016 | 0.025 |
| formbar_uniform | 2 | 0.330 | 0.460 | 0.025 | 0.027 | 0.750 | 0.404 | -1.2 | -0.309 | 0.018 | 0.027 |

\* pos_y-bezogene Spalten ungültig (siehe MESSFEHLER oben).

## Rohbeobachtungen (ohne pos_y-Schlussfolgerung)

- kurt_pos_axis: formbar_matched +1.4…+2.3 (spitze Form), formbar_uniform konstant
  -1.2 (flache Form), formbar_only +77…+81 (degeneriert). Die Form der pos_y-Ziehung
  landet also im factor subspace — bei formbar_only allerdings kollabiert.
- sub_mcc: formbar_uniform (0.237–0.330) ≈ formbar_matched (0.223–0.288) >
  formbar_only (0.119–0.131). Kein matched-Vorteil der spitzen Form gegenüber uniform.
- scale/hue/bg-Achsen: matched und uniform deutlich besser als only (Kontrollarm
  bestätigt den no-prior-Kollaps).
