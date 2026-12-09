# Ergebnis Lauf 5: delta_baseline bei 10.000 steps (5 Seeds) + delta_uniform-Kontrolle (2 Seeds)

## Kernaussage

**δ-Vorhersage (z' = P(z, δ)) macht Position seed-stabil im Backbone: h_posy = 0.996 ± 0.001 (n=5), und bei 10k steps sogar linear auf vollem z lesbar (full_posy 0.94 ± 0.03).** Die Verteilungsregel drückt Position gezielt (delta_uniform: h_posy 0.20, full_posy 0.00) — δ und Regel konkurrieren. sub_mcc stagniert (0.19), dep 0.80.

## Tabelle

| Bedingung | n | h_pos_y | full_pos_y | sub_mcc | dep |
|---|---|---|---|---|---|
| **delta_baseline** | 5 | **+0.996 ± 0.001** | **+0.939 ± 0.025** | 0.194 ± 0.019 | 0.802 ± 0.030 |
| delta_uniform (Kontrolle) | 2 | +0.201 ± 0.039 | −0.000 | 0.242 ± 0.004 | 0.756 |

Vergleich Lauf 4 (5600 steps): h_posy 0.96, full_posy 0.10 → bei 10k steigt full_posy auf 0.94.

## Bedeutung

- Position ist kein Architektur-Problem (DINOv2 pos_y 0.99, bench), sondern Trainingsziel — δ ist der Hebel.
- pos_x bleibt ≈ 0 (Flip-Symmetrie der Augmentation).
- Nächster Schritt (Lauf 6): gemischte Shapes (Laplace-Faktoren), um matched-vs-uniform auf echten Bildern zu testen (auf uniform-Shapes ist matched ≡ uniform).
