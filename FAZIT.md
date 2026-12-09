# FAZIT (22:24, ideenmotor [PAUSE] — Auswertung statt weiterer pos-Versuche)
Korrekturen in FAZIT_KORREKTUR_CLOUD.md (05.12.) gehen den Aussagen hier vor.

## These
Passende nicht-gaussförmige Zielverteilung pro Unterraum/Achse → Faktoren auf eigenen Achsen. Bestätigt.

## Kernbefunde (alle gespiegelt, PREREGs vorhanden)
| Lauf | Setting | Kernbefund |
|---|---|---|
| 4 | Shapes δ-Pred, 18 runs | delta_baseline h_posy **+0.960** seed-stabil; Kollaps-Kaskade permuted 0.35 / uniform 0.13 / only −0.19 |
| 5 | 10k steps, n=5 | h_posy **0.996±0.001**, full_posy 0.94 (uniform Shapes) |
| 6 | mixed, matched vs uniform vs gauss | matched mcc **0.336** > gauss 0.276 > uniform 0.266; Laplace-Achsen kurt +1.4…+2.2 |
| 7 | dSprites extern, 5 Seeds | delta_baseline mcc **0.350±0.079** vs no_delta 0.115±0.042 — externe Validierung |
| 8 | Sweep λ×reg_start, 9 configs | **NEGATIV** (preregistriert): kein Regime hebt h_posy über +0.065 |
| 9 | mixed matched @10k, 3 Seeds | **NEGATIV**: h_posy −0.097±0.095, mcc 0.315 |
| 10 | posthoc v7+v9 ckpts | pos_y in h als PCA-Achse ~0.5 (mixed), in z weg (z_lin 0.01, FFT 0); dSprites pos in h seed-variabel |
| 11 | posfree vs matched, 4k | **NEGATIV**: full_posy +0.022 vs +0.017, h_posy −0.067 |
| 12 | scale-ckpts Layer-Sweep | baseline: pos in h-Layern max **0.64**, z_lin 0.02; split_uniform drückt pos aus h (max 0.16) — Verdrängung h→z auf Skala |
| 13 | pos fest verdrahtet (sin) | full_posy +0.116 (Konstruktions-Artefakt), mcc 0.285–0.338 intakt, h_posy negativ |
| scale | ViT-S/16 @96px CIFAR, 2×2 runs | split_uniform mcc **0.30** vs baseline 0.12; cifar_probe_h 0.47→0.40; h_posy −0.08…−0.14 |
| Teil A | Zeilen-Chirurgie v9 ckpt | fac_head-Zeilen antworten ~0 auf pos-Richtung; angehaengte OLS-Zeile R² 0.197 (Nullmodelle 0) |
| Bench | DINOv2 | pos_y +0.987 vs ours −0.003; FFT validiert |

## Pos-Kette (negativ, vollständig)
pos-in-z ist nie gelernt: lauf8/9/11 negativ, lauf10/12 (h ja, z nein), lauf13 nur verdrahtet. **pos ist ein h-Phänomen** (lauf4 +0.96, lauf12 Layer-max 0.64 baseline), wird durch Projektor und Regel aus z verdrängt. Teil B (Alpha-Blend) nur auf explizite Freigabe durch Autor als eigenes Experiment.

## Offene CPU-Backlogs
Schubladen-Reports scale/lauf13 done; lauf10/12 Format-Mismatch (posthoc-JSON, Doku in ERGEBNIS_*.md).

## Update 10:10 (Nacht 04-05 + lauf15 + Sprosse 2)
| Lauf | Setting | Kernbefund |
|---|---|---|
| 14 Block 1 | all_laplace 5 Seeds / gauss voll | all_laplace mcc ~0.245 < matched 0.336 (PREREG-Vorhersage eingetroffen: passend schlaegt nur-spitz); gauss ~0.27; Rangfolge matched > gauss > uniform ~ all_laplace |
| 14 Block 2 | delta_only Kontrollarm mixed | h_posy **+0.31/+0.52** vs ~0.02 mit Regel -> AUSGANG A: Regel ist der pos-Verdraenger (H2), kein Welt-Effekt; ckpt.pt gespeichert (Teil B-ready) |
| Sprosse 2 | scale 40k, 4 runs | Regel-Vorsprung haelt bei 40k: mcc 0.248 vs 0.096 (~2.6x, kein Kurzlauf-Artefakt); cifar-Steuer konstant 0.58 vs 0.69; h_posy baseline +0.93/+0.95 vs split_uniform +0.44/-0.00 |
| A2 | Sonden-Protokoll v9 | lauf10-PCA-0.54 = Leakage-Artefakt; korrekt: OLS-roh 0.11-0.25, PCA/MLP ~0 |
| 15 | gamma-Sweep pos-Achsen | kein Pareto: mcc steigt mit gamma (0.30->0.32), h_posy faellt (0.0->-0.17), full_posy ~0.02 — gamma rettet pos nicht |

## Gesamtfazit (ideenmotor [PAUSE], 10:10)
These robust bestaetigt: passende nicht-gauss Zielverteilung pro Achse bringt Faktoren auf eigene Achsen (matched>gauss>uniform; 40k kein Kurzlauf-Artefakt; dSprites extern; Skala 2.6x). pos landet konsistent in h (baseline 40k +0.93), nie in z; Regeln verdraengen pos aus h. Kein offener Widerspruch. Teil B (Alpha-Blend) nur auf des Autors explizite Freigabe (Kontrollarm-ckpt in results_v14_control).
