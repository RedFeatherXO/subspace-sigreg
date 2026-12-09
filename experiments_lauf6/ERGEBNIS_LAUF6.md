# Ergebnis Lauf 6 (Pilot + Nacht-Zwischenstand)

## Pilot (mixed Shapes: scale/bg Laplace, 2 Seeds × 2000 steps)

| Bedingung | sub_mcc | addr | Laplace-Achsen Kurtosis (Ziel +3) |
|---|---|---|---|
| **delta_matched** | **0.33 / 0.35** | 0.50 | +1.0…+1.8, +1.5 |
| delta_uniform | 0.26 / 0.29 | 0.50 / 1.00 | alle ≈ −1.15 |

→ Auf gemischten Verteilungen gewinnt die passende Regel (matched > uniform) und die Laplace-Achsen bekommen spitze Form. h_posy bei 2k steps noch negativ (Position braucht Länge, siehe Lauf 5: 0.996 @10k).

## Nacht (5 Seeds × 5600 steps, läuft)

matched + uniform, mixed Shapes, ckpts werden gespeichert → danach volle Schubladen-Reports (make_schubladen.py → Schubladen_Lauf6.html).

## Geplant danach (des Autors GAUSS_ARM, geprüft: scopeguard [IM SCOPE], devil4: achsenweise axis_reg(gaussian), nicht SIGReg)

Dritter Arm `gauss` (achsenweise gauss-Ziel) + optional `laplace`-auf-allen als schärfster Kontrast — matched vs uniform vs gauss vs laplace, gleiche Seeds/Steps/Metriken.

## Nacht (5 Seeds × 5600 steps, mixed Shapes)

| Bedingung | sub_mcc | addr | h_pos_y |
|---|---|---|---|
| **delta_matched** | **0.336** | 0.30 | −0.16 |
| delta_uniform | 0.266 | 0.50 | −0.10 |

→ matched > uniform über 5 Seeds stabil (Abstand 0.07 > Streuung). Laplace-Achsen-Kurtosis bei matched +1.4…+2.2 (Ziel +3), uniform ≈ −1.1. h_posy bei mixed Shapes negativ — dort ist Form/MCC der Unterschied, nicht Position (Lauf 5: pos_y 0.996 @10k auf uniform Shapes).

## Nächster Arm (GAUSS_ARM, Autor)

delta_gauss (achsenweise gauss-Ziel) als dritte Kontrolle läuft als Pilot.
