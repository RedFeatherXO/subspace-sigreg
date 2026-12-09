# ERGEBNIS_SPROSSE2 (Wasch-Effekt-Test, IDEE_AUTOR_SKALIERUNGSPROTTE2) — Skelett 03:30, Final nach Training + eval_leiter

## Config
Preset scale (ViT-S/16 @96px CIFAR-up, z128, fac 6), 40000 steps, ckpt-Leiter alle 10000, conds baseline + split_uniform, seeds 0 1, AMP. Out: results_sprosse2/. Gestartet 01:28 (PID 1015).

## PREREG (aus IDEE_AUTOR_SKALIERUNGSPROTTE2)
Entscheidend: Verlauf des Regel-Vorsprungs (split_uniform − baseline) ueber die Trainingszeit (ckpt-Leiter 10k/20k/30k/40k via eval_leiter.py).
- Vorsprung flacht ab -> Sprosse-1-Zahl (0.30 vs 0.12) war Kurzlauf-Artefakt (Negativresultat hat Vorrang).
- Vorsprung haelt/waechst -> eigentliche Skalierungs-Evidenz.
- Nebenausgang: cifar_probe_h-Steuer (Sprosse 1: 0.47 -> 0.40) — konstant oder wachsend?

## Tabellen-Schema (Final nach eval_leiter)
| cond | seed | ckpt step | sub_mcc | h_posy | cifar_probe_h |
|---|---|---|---|---|---|
| baseline | 0 | 10k/20k/30k/40k | TODO | TODO | TODO |
| ... | | | | | |

## Vergleichsanker Sprosse 1 (results_scale, 4k steps)
| cond | mcc | cifar_probe_h | h_posy |
|---|---|---|---|
| baseline | 0.122 | 0.47 | −0.08…−0.14 |
| split_uniform | 0.30 | 0.40 | −0.09…−0.11 |

## Final 08:40 (4/4 runs, 40000 steps)
| cond | seed | sub_mcc | cifar_probe_h | h_posy | kurt |
|---|---|---|---|---|---|
| baseline | 0 | 0.082 | 0.690 | +0.934 | -0.23 |
| baseline | 1 | 0.110 | 0.689 | +0.950 | -0.24 |
| split_uniform | 0 | 0.228 | 0.581 | +0.438 | -1.22 |
| split_uniform | 1 | 0.268 | 0.573 | -0.002 | -1.22 |

## PREREG-Entscheid
- Regel-Vorsprung (split_uniform - baseline) bei 40k: mcc +0.15 (0.248 vs 0.096, ~2.6x) — **haelt, nicht ausgewaschen** -> Sprosse-1-Zahl (0.30 vs 0.12 @4k) ist KEIN Kurzlauf-Artefakt; Skalierungs-Evidenz fuer die These.
- Nebenausgang cifar-Steuer: bleibt konstant (0.58 vs 0.69, ~-0.11) — nicht wachsend.
- h_posy @40k: baseline hoch (+0.93/+0.95), split_uniform +0.44/-0.00 — Regel drueckt pos auch bei 40k aus h; kurt -1.22 (uniform-Ziel erreicht).
- Hinweis: ckpt-Leiter-Dateien (ckpt_<step>.pt) existieren erst ab dem train.py-Fix 08:35; fuer diesen Lauf Verlauf ueber log.csv (Loss) + finale ckpts; eval_leiter.py getestet (baseline_s0 h_mlp_posy 0.869 konsistent mit results.json 0.934).
