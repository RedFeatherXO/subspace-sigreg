# LEAKAGE_MATRIX (CPU-Doku, 02:30) — welche Faktoren in welchen z-Bändern/Sonden leaken

Quellen: fft_results (DINOv2), fft_own_results (v7-dSprites ckpt, N=1024), fft_v9_results (v9 mixed ckpts, N=1024), a2_results (v9 Sonden-Protokoll), posthoc_scale_results (lauf12).

## Spektral (FFT pos/faktor-Sweep -> argmax-hit auf Zielfrequenz in z)
| Faktor | v7 dSprites z (fft_own) | v9 mixed z (fft_v9) | scale z (lauf12) | untrainiert-Null |
|---|---|---|---|---|
| shape | 0.44 | — | — | 0.06 |
| scale | 0.52 | — | — | 0.08 |
| orientation | 0.00 | — | — | 0.00 |
| pos_x | 0.02 | — | 0.00 | 0.00 |
| pos_y | 0.03 | 0.00–0.02 | 0.01–0.02 | 0.00 |

## Sonden (A2, einheitliches Protokoll, v9 mixed, pos_y in h)
| Leser | s0 | s1 | s2 | Null |
|---|---|---|---|---|
| OLS roh | 0.109 | 0.128 | 0.253 | ~0.01 |
| OLS PCA-5 (train-fit) | 0.001 | 0.001 | 0.001 | — |
| MLP Early Stopping | −0.003 | −0.006 | −0.002 | — |

## Leakage-Befund
- shape/scale leaken sauber in eigene z-Bänder (v7); pos_x/pos_y/orientation leaken spektral NICHT in z (alle Quellen, Null ~0).
- pos_y in h: nur schwach via OLS-roh (0.11–0.25); PCA-5 und MLP ~0 unter korrektem Protokoll (lauf10-PCA-0.54 war Leakage-Artefakt).
- Kein pos-Band in z, das eine Spektral-Regel adressieren koennte — Spektral-Regel wuerde pos nicht retten; sie kann hoechstens Form-Baender (shape/scale) praeziser regeln.
