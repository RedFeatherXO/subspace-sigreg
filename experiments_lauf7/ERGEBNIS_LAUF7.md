# Lauf 7: dSprites (externe Validierung)

## Pilot (2 Seeds × 2000 steps, 64px dSprites-Generator)

| Bedingung | sub_mcc | h_pos_x | h_pos_y |
|---|---|---|---|
| delta_baseline | 0.19 / 0.23 | +0.38 / +0.02 | +0.45 / −0.04 |
| no_delta | 0.08 / 0.07 | +0.08 / +0.00 | −0.04 / −0.16 |

→ δ-Vorhersage verdoppelt sub_mcc auch auf externem Datensatz. h_posy seed-variabel bei 2k (Position braucht Länge).

## Night läuft (5 Seeds × 5600 steps, no_delta + delta_baseline)
## Nacht (5 Seeds × 5600 steps) — extern validiert

| Bedingung | sub_mcc | h_pos_x | h_pos_y |
|---|---|---|---|
| **delta_baseline** | **0.350 ± 0.079** | +0.20 | +0.13 |
| no_delta | 0.115 ± 0.042 | −0.14 | −0.16 |

→ δ-Vorhersage verdreifacht den MCC auf dSprites, stabil über 5 Seeds (Abstand > Streuung). Externe Validierung bestanden.
