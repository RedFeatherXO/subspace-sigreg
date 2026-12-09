# ERGEBNIS_LAUF12 (lauf12_scale_posthoc_probes, eval-only, 21:45)

PREREG_SCALE.md vor Start. 4 scale-ckpts (baseline/split_uniform × s0/s1), N=6000 Shapes @96px, Layer-Sweep 12 Layer + h + z + PCA10 + FFT. (Erster Lauf OOM -> no_grad-Fix + N=6000.)

## Ergebnis pro ckpt
| ckpt | h_lin_posy (final) | max Layer lin pos_y | z_lin_posy | PCA10 pos_y | FFT z hit |
|---|---|---|---|---|---|
| baseline_s0 | 0.248 | **0.477** | 0.025 | 0.001 | 0.023 |
| baseline_s1 | 0.396 | **0.637** | 0.023 | 0.001 | 0.000 |
| split_uniform_s0 | 0.051 | 0.120 | 0.027 | 0.001 | 0.008 |
| split_uniform_s1 | 0.053 | 0.160 | 0.024 | 0.002 | 0.023 |

## Befund (PREREG)
1. **baseline (ohne Verteilungsregel): pos_y sitzt in h** — bis zu lin-R² 0.64 in mittleren Layern (final h 0.25–0.40). Aber **z_lin_posy ≈ 0.02** — Projektor allein verdrängt pos bereits ohne Regel.
2. **split_uniform drückt pos zusätzlich aus h** (max Layer 0.12–0.16 vs 0.48–0.64 baseline) — die Regel entfernt pos auf Skala schon im Backbone; konsistent mit mcc-Gewinn (0.30) und h_posy-negativ in ERGEBNIS_SCALE.
3. FFT pos_y in z: ~0 überall. PCA10: 0.001 — pos ist keine Top-PCA-Achse auf Skala.

## Fazit zur These
Verdrängung h→z tritt auf Skala auf (baseline: pos in h, nicht in z), und die Regel verschärft sie (pos raus aus h). "pos auf eigener Achse in z" gelingt auch bei ViT-S/16 nicht — pos ist bestenfalls ein h-Phänomen (baseline), nie in z. Nächster Schritt lt. ideenmotor: pos-spezifische Architektur oder Fazit der These.
