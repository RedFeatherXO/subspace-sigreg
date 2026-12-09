# PREREG Nachtqueue (FREIGABE 23:35, BEFEHL im Spiegel) — vor Start niedergeschrieben

## Block 1: TESTAUFRAG_AUTOR_ALL_LAPLACE (erster GPU-Block, mixed 5600 steps, Seeds 0-4)
- all_laplace (axis_reg laplace auf ALLEN 5 Achsen) 5 Seeds; gauss Seeds 2-4 (0,1 aus v6_gauss pilot) zur Vollstaendigung.
- Entscheidend: sub_mcc. Vorhersagen (keine "beides plausibel"):
  - Adresse-These (Regel wirkt WEIL sie passt): all_laplace DEUTLICH unter matched (0.336) — 3 uniforme Faktoren auf spitze Achsen gezwungen = verbogen.
  - ICA-Alternative (jedes spitze Ziel hilft): all_laplace auf/ueber matched. Hinweis ehrlich protokolliert: gauss-Pilot 0.276 > uniform 0.266 (n=2) deutet in ICA-Richtung — echtes These-Risiko.
- Vergleichsanker: matched 0.336, uniform 0.266, gauss 0.276 (lauf6).

## Block 2: Kontrollarm delta-only mixed (ERGAENZUNG2, 2 Seeds x 4000 steps, ckpt.pt wird gespeichert)
- Entscheidend: full_posy / h_posy vs lauf5 (0.94) und Regel-Aermen (~0.02).
  - A (full_posy hoch ~0.9): Regel ist der Verdraenger (H2 gestuetzt).
  - B (full_posy niedrig): mixed-Welt allein veraendert das Kraeftemessen (Welt-Effekt).

## Block 3: Sprosse 2 Wasch-Effekt (IDEE_AUTOR_SKALIERUNGSPROTTE2, NUR nach Block 1+2, ~00:15)
- scale-Preset, 40k steps, ckpt-Leiter alle 10k, conds baseline+split_uniform, seeds 0 1, eval-only ueber Leiter.
- Entscheidend: Verlauf (split_uniform - baseline) ueber Trainingszeit. Abflachen = Kurzlauf-Artefakt (Negativresultat hat Vorrang); halten/wachsen = Skalierungs-Evidenz.

## A2 (CPU-parallel, KORREKTUR_AUTOR_A2_SONDEN): einheitliches Sonden-Protokoll auf v9 (3 Seeds)
OLS-roh, OLS-PCA5 (PCA nur auf Train-Split), MLP mit Early Stopping, Nullmodelle. Erwartung NEUTRAL. Doku-Regel: keine "0.5 aus h"-Behauptung vor A2.
