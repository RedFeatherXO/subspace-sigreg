# ERGEBNIS_LAUF8 (Stufe 0 POSITION_RETTEN): 2D-Sweep lam x reg_start

Design: 9 configs (lam in {0.01,0.05,0.2} x reg_start in {0,500,2000}), 1 Seed (0), 2000 steps, mixed Shapes, delta_baseline-Grundgeruest, PREREG.md vor Start. Entscheidend: h_posy; Optimum nur wenn h_posy hoch UND (mcc>=0.30 oder dep<=0.5).

| lam | reg_start | sub_mcc | h_posy | dep | kurt_mean | PREREG-Optimum? |
|---|---|---|---|---|---|---|
| 0.01 | 0 | 0.335 | -0.042 | 0.521 | -0.21 | nein |
| 0.01 | 500 | 0.209 | -0.031 | 0.954 | -1.17 | nein |
| 0.01 | 2000 | 0.146 | -0.016 | 0.009 | +1.08 | nein |
| 0.05 | 0 | 0.395 | +0.065 | 0.257 | -0.63 | nein |
| 0.05 | 500 | 0.384 | -0.076 | -0.074 | -0.23 | nein |
| 0.05 | 2000 | 0.156 | -0.019 | 0.006 | +0.93 | nein |
| 0.2 | 0 | 0.319 | -0.205 | 0.537 | -0.32 | nein |
| 0.2 | 500 | 0.362 | -0.120 | 0.542 | -0.01 | nein |
| 0.2 | 2000 | 0.152 | -0.014 | 0.014 | +1.07 | nein |

**Befund: NEGATIVRESULTAT (praeregistriert).** Kein Config erfuellt das PREREG-Optimum. h_posy bleibt ueberall <= +0.065 (beste: lam=0.05 start=0, mcc 0.395, h_posy +0.065, dep 0.257) — weit unter Lauf-4/5-Niveau (+0.96/+0.996 auf uniform Shapes @5.6k/10k). Hoheres lam=0.2 verschlechtert h_posy (-0.205 @start=0). Später reg_start (2000) loest mcc ein (0.15) ohne h_posy zu heben.

Vergleich: lam=0.05, start=0 ist einzig positive h_posy — aber 1 Seed, nicht signifikant gegen Lauf-5-Streuung.

**Empfehlung (Stufe 1/2 lt. AUFTRAG_AUTOR_POSITION_RETTEN):** Reine Dosierung (lam) + Curriculum (reg_start) rettet Position unter der Form-Regel NICHT im Sweep-Rahmen. Naechster Schritt: Stufe 2 — Posthoc auf eigenem delta-Backbone (h_posy war in Lauf 4 +0.96 auf h) bzw. laengeres Training mit matched-Regel (Lauf 5 zeigte 0.996 @10k uniform; mixed+matched @10k fehlt). FFT-own (fft_own_results.json): shape/scale spektral sauber in z, Position nicht — konsistent.

Nebenbefund fft_own: trained_z argmax-hits shape 0.44 / scale 0.52 vs untrainiert 0.06/0.08; posX/posY 0.02/0.03; orientation 0. Random-Proj erbt Peaks (z oszilliert selbst).
