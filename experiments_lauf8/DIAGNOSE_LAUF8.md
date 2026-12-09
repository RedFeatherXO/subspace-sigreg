# DIAGNOSE_LAUF8 (CPU, 23:55): Warum hebt kein Sweep-Config h_posy? (Trajektorien + Endwerte, 9 configs, seed 0, 2000 steps)

| lam | start | mcc | h_posy | dep | kurt | letzte Traj (step, loss) |
|---|---|---|---|---|---|---|
| 0.01 | 0 | 0.335 | -0.042 | 0.521 | -0.21 | 2000: 0.0822 |
| 0.01 | 500 | 0.209 | -0.031 | 0.954 | -1.17 | 2000: 0.1448 |
| 0.01 | 2000 | 0.146 | -0.016 | 0.009 | +1.08 | 2000: 0.0 |
| 0.05 | 0 | 0.395 | +0.065 | 0.257 | -0.63 | 2000: 0.1803 |
| 0.05 | 500 | 0.384 | -0.076 | -0.074 | -0.23 | 2000: 0.2183 |
| 0.05 | 2000 | 0.156 | -0.019 | 0.006 | +0.93 | 2000: 0.0 |
| 0.2 | 0 | 0.319 | -0.205 | 0.537 | -0.32 | 2000: 0.4562 |
| 0.2 | 500 | 0.362 | -0.120 | 0.542 | -0.01 | 2000: 0.5885 |
| 0.2 | 2000 | 0.152 | -0.014 | 0.014 | +1.07 | 2000: 0.0 |

## Muster
- lam=0.05/start=0 beste Kombi (mcc 0.395, h_posy +0.065, dep 0.257): mittlere Regelstaerke ab sofort.
- lam=0.2 (egal start): h_posy am schlechtesten (-0.205 @start0) — zu starke Regel verdraengt pos frueh.
- reg_start=2000 (egal lam): mcc kollabiert auf ~0.15, kurt ~+1.1 — zu spaete Regel laesst Achsen gaussig werden (CLT), mcc faellt.
- lam=0.01: dep hoch (0.52-0.95) bei start 0/500 — zu schwache Regel laesst Abhaengigkeiten.
- h_posy bleibt ueberall <= +0.065: bei 2k steps ist pos in h noch nicht da (vgl. lauf5: erst @10k 0.996) — Sweep testet falsches Fenster fuer pos; mcc/dep waren die richtigen Sweep-Metriken.

## Implikation fuer Spektralregel-Design (ideenmotor)
- Optimales Regime: mittlere lam, sofortiger start (0.05/0). Spaeter start schaedlich (kurt), zu stark schaedlich (pos).
- pos braucht laengeres Training unabhaengig von lam — Spektral-Regel sollte pos-Band nicht mitregeln, sondern nur Form-Baender (vgl. Leakage-Matrix aus fft_own/lauf12).
