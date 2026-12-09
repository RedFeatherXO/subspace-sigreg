# Spektralregel-Design + Leakage-Matrix (ideenmotor-Liste Punkt 1, CPU-Doku, 00:26)

## Leakage-Matrix (aus fft_own v7-dSprites + lauf12 scale FFT, N=1024/512 Sweeps, Zielfrequenzen pro Faktor)
| Faktor | dSprites z FFT hit (f) | scale z FFT hit (f=11/13) | spektral in z? |
|---|---|---|---|
| shape (f0/f3) | 0.44 | — | JA (v7) |
| scale (f1/f5) | 0.52 | — | JA (v7) |
| orientation (f2/f7) | 0.00 | — | NEIN |
| pos_x (f3/f11) | 0.02 | 0.00–0.02 | NEIN |
| pos_y (f4/f13) | 0.03 | 0.01–0.02 | NEIN |

Kopplung: shape/scale koppeln in eigene Baender (sauber), pos koppelt nirgends — pos ist spektral nicht in z (konsistent mit A2/lauf10/12: pos schwach in h, weg in z).

## Design-Entwurf Spektral-Regel (fuer Pilot NACH Nachtqueue, mit PREREG)
- Idee: Verteilungsregel im Frequenzraum der z-Achsen statt Zeitdomaene — pro Achse FFT, Ziel: pos-Band NICHT regeln, Form-Bänder (shape/scale) auf passende spektrale Form regeln.
- Motivation aus DIAGNOSE_LAUF8: optimales Regime lam=0.05/start=0; pos braucht laengeres Fenster und wird von starker Regel verdraengt -> spektrale Regel koennte pos-Band gezielt ausklammern.
- devil4-Auflagen: Leakage-Matrix zuerst (done, oben), Nullmodelle (random Projektionen), kein Fishing (PREREG vor Pilot).
- Pilot-Treppe: 2 Seeds x 2k smoke -> PREREG -> night.

## Warum-Diagnose-Rest (Punkt 2)
- Erledigt: DIAGNOSE_LAUF8.md (Trajektorien) + ERGEBNIS_A2.md (Sonden-Konsistenz, lauf10-PCA war Leakage).

## Nachtrag 13:10: Kopf-Redesign (IDEE_AUTOR_BENCHMARKS_KOPFREDESIGN.md Teil 2, Autor)
- "Linear wegen Falten" war hinreichend, nicht nötig. Falten anders beseitigen:
  (i) Formziele bestrafen Falten bereits (Misch-Randformen verfehlen die Zielform),
  (ii) explizite Achsen-Reinheits-Strafen,
  (iii) spektraler Reinheits-Verlust als prinzipielle Anti-Falten-Kraft (Falten verteilt Energie auf fremde Achsen/Frequenzen -> wird bestraft).
- Design-Entscheidung Spektral-Pilot: NICHTLINEARER Kopf pro Achse (MLP-Schublade) + Reinheits-Verlust statt linearem Kopf.
- Ehrliche Einschraenkung: Nichtlinearitaet allein rettet pos nicht (posfree zeigte: ohne Forderung nichts; linearer Kopf trug pos bei delta_only 0.94). Kopf-Tausch nur gepaart mit forderndem Signal sinnvoll.
