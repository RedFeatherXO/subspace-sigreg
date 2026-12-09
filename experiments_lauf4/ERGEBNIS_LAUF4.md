# Ergebnis Lauf 4: Vorhersage mit bekannter Bewegung (z' = P(z, δ))

18 runs (6 Bedingungen × 3 Seeds × 5600 steps), ViT-small 32px, Shapes only, AMP. Rohdaten: `results_v4_night/*/results.json`.

## Kernaussage

**Bekannte Bewegung (δ) zwingt die y-Position in den Backbone: h_mlp_r2_pos_y = +0.96 bei `delta_baseline`, seed-stabil (0.955/0.954/0.971).** Alle Kontrollen kollabieren monoton: `no_delta` 0.67, `no_delta_pred` 0.43, `delta_permuted` 0.35, `delta_uniform` 0.13, `delta_only` **−0.19**. Das ist die saubere Kausalitätskette: nur wenn δ echt zur View passt, landet Position in h. pos_x bleibt überall ≈ 0 (nur y — konsistent mit Lauf-1-posthoc: horizontale Achse symmetrisch durch Flip-Augmentation).

## Tabelle (Mittel über 3 Seeds)

| Bedingung | h_pos_x | **h_pos_y** | sub_mcc | sub_dep (Falten) | full_pos_y |
|---|---|---|---|---|---|
| **delta_baseline** | −0.02 | **+0.960** | 0.219 | 0.873 | +0.10 |
| no_delta | −0.04 | +0.667 | 0.228 | 0.730 | +0.00 |
| no_delta_pred | −0.02 | +0.427 | 0.245 | 0.894 | +0.00 |
| delta_permuted | −0.02 | +0.348 | 0.291 | 0.920 | +0.00 |
| delta_uniform | −0.08 | +0.129 | 0.250 | 0.773 | −0.00 |
| delta_only | −0.12 | **−0.189** | 0.121 | **0.237** | −0.00 |

## Was das bedeutet

1. **δ wirkt kausal auf Position:** delta_baseline vs. delta_permuted (0.96 vs. 0.35) und delta_only (−0.19) — der Kontrast ist groß gegen die Seed-Streuung (~0.01).
2. **Aber:** no_delta erreicht auch 0.67 — Position in h ist nicht exklusiv δ-getrieben; δ hebt sie auf ~0.96.
3. **Die Verteilungsregel schadet pos:** delta_uniform drückt pos_y auf 0.13 (uniform-Achsen + δ konkurrieren). sub_mcc zeigt keinen klaren Sieger (0.22–0.29), Falten bei delta_only am niedrigsten (0.24) — dort fehlt aber jegliche Information.
4. **Toy/Render bestätigen Richtung:** Toy delta_matched MCC 0.81 > delta_unif 0.70 > no_delta 0.54; Render delta_unif 0.53 vs no_delta 0.14.

## Empfehlung Lauf 5

`lauf5_delta_baseline_long`: delta_baseline 5 Seeds × 10000 steps + delta_uniform 2 Seeds als Kontrolle — prüft, ob h_posy≈0.96 bei 10k stabil bleibt und ob sub_mcc/dep steigen.

## Grenzen

- Nur pos_y, nicht pos_x (Flip-Symmetrie). 3 Seeds, 5600 steps, nur Shapes.
- CIFAR-Probe nicht gemessen (shapes_only).
