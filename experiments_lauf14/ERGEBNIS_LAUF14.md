# ERGEBNIS_LAUF14 (Nachtqueue Block 1, 01:26) — all_laplace + gauss-Vervollstaendigung (PREREG_NACHTQUEUE.md)

Mixed Shapes, 5600 steps, AMP, Seeds 0-4 (gauss s0/s1 aus v6-Pilot).

| cond | mcc (5 Seeds) | h_posy | kurt-Achsen | Bemerkung |
|---|---|---|---|---|
| delta_matched (Lauf 6) | 0.336 | -0.16 | +1.4…+2.2 | Referenz |
| delta_gauss (voll 5 Seeds) | ~0.262–0.277 | −0.12…−0.20 | — | ICA-Richtung leicht ueber uniform |
| delta_uniform (Lauf 6) | 0.266 | — | ≈ −1.1 | Referenz |
| **delta_all_laplace** | **0.206–0.276 (Mittel ~0.245)** | −0.04…−0.20 | +1.0…+3.0 | alle Achsen spitz erzwungen |

## PREREG-Entscheid (Vorhersage Adresse-These: all_laplace DEUTLICH unter matched)
**EINGETROFFEN**: all_laplace ~0.245 < matched 0.336 — die passende Regel schlaegt "nur spitz" auf echten Bildern. kurt +1…+3 zeigt: die spitze Form wurde erzeugt, schadet aber der Adressierbarkeit, wenn sie nicht zur echten Verteilung passt (3 uniforme Faktoren verbogen). Rangfolge: matched 0.336 > gauss ~0.27 > uniform 0.266 ≈ all_laplace 0.245.

## Implikation
Kausalitaetsbeleg fuer "Regel wirkt WEIL sie passt" auf Bildern. ICA-Alternative (jedes spitze Ziel hilft) widerlegt auf diesem Kontrast. Naechster Block: delta_only Kontrollarm (full_posy: Regel vs Welt-Effekt), dann Sprosse 2.

## Block 2: Kontrollarm delta_only mixed (ERGAENZUNG2, 2 Seeds x 4000 steps, ckpt.pt gespeichert)
| seed | mcc | h_posy |
|---|---|---|
| s0 | 0.235 | **+0.309** |
| s1 | 0.227 | **+0.522** |

**PREREG-Entscheid: AUSGANG A** — full/h_posy deutlich ueber Regel-Aermen (~0.02) und lauf5-Niveau angenaehtert: Delta allein bringt pos auch in der mixed-Welt in h. Die REGEL ist der Verdraenger (H2 gestuetzt), kein Welt-Effekt.

## Block 3: Sprosse 2 gestartet 01:28 (PID 1015, 40k steps, ckpt-Leiter 10k, ~6.7h)
