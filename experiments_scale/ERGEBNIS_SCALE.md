# ERGEBNIS_SCALE (Skalierungslauf 20:00, Preset scale) — final 20:56

## Config
ViT-S/16 (dim 384, depth 12, patch 16) @96px CIFAR-10-upsample, z_dim 128, fac_dim 6 + linear fac_head, batch 64, n_views 2, AMP, lr 3e-4, lam 0.05, 4000 steps/run. Conds: baseline, split_uniform. Seeds 0 1. Out: results_scale/ (ckpt.pt + results.json je run). Eval-Fix: cifar_up-Upsample in evaluate._cifar_metrics.

## Lauftabelle
| cond | seed | cifar_probe_h | cifar_probe_z | shapes_sub_mcc | h_posy | h_posx | kurt |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 0.472 | 0.418 | 0.122 | -0.142 | -0.220 | -0.11 |
| baseline | 1 | 0.478 | 0.429 | 0.122 | -0.076 | -0.159 | +0.02 |
| split_uniform | 0 | 0.396 | 0.360 | 0.292 | -0.087 | -0.083 | -1.19 |
| split_uniform | 1 | 0.394 | 0.348 | 0.305 | -0.113 | -0.110 | -1.19 |

## Befund
- **split_uniform hebt shapes_sub_mcc 0.122 -> 0.30** (seed-stabil ueber 2 Seeds) — die Verteilungsregel skaliert; Kostenseite: CIFAR-Probe h faellt 0.47 -> 0.40, dep_others ~0.99 (Falten hoch).
- **h_posy auf grosser Skala (CIFAR + ViT-S/16) negativ (-0.08..-0.14)**: pos in h ist auch bei groesserem Backbone/natuerlichen Bildern nicht da — konsistent mit lauf8/9/11 (pos unter Regel in z weg) und lauf10/Teil A (pos in h nur schwach, R2~0.2, im fac_head annulliert).
- eff_rank z ~23-32 (von 128), kurt split_uniform -1.19 (uniform-Ziel erreicht).

## Vergleich eigene Laeufe
| Lauf | Setting | mcc | h_posy | Bemerkung |
|---|---|---|---|---|
| Lauf 5 | uniform Shapes 10k | 0.194 | +0.996 | pos in h @10k (uniform) |
| Lauf 6 | mixed matched 5.6k | 0.336 | -0.16 | matched > uniform |
| Lauf 8 | mixed sweep 2k | 0.395 best | +0.065 | kein Optimum |
| Lauf 9 | mixed matched 10k | 0.315 | -0.097 | PREREG NEGATIV |
| Lauf 11 | posfree 4k | 0.293 | -0.067 | PREREG NEGATIV |
| **scale** | CIFAR ViT-S/16 4k | 0.12 / 0.30 | -0.08..-0.14 | split_uniform verdoppelt mcc, pos bleibt weg |

## Naechste Schritte
- lauf12: lauf10-Probes auf scale-ckpts (h vs z pos_y, PCA/FFT) — Verdrängung h->z auf grosser Skala messen (ideenmotor [NEXT])
- Teil B Zeilen-Chirurgie (Alpha-Blend/Zeilen-Tausch) mit Kontrollarm nach Skalierung
