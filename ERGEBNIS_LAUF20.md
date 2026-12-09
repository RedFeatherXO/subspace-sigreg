# ERGEBNIS LAUF 20 — gemeinsamer nichtlinearer Kopf statt linearem fac_head (C-008), 5.600 Steps, 30/30 Runs

Begriffe nach BEGRIFFE.md. PREREG: experiments_lauf20/PREREG.md. Vergleichsbasis: Lauf 18 (linearer fac_head, sonst gleicher Code). Unconditioned predictor (Nullen statt δ). 0 Tracebacks. Manipulations-Check Welt B OK (phys_kurt scale/bg = 1.3/1.3 in allen B-Runs).

## Primäre Tests (exakter Permutationstest, zweiseitig, α = 0.05)

- **Test 1 (PREREG):** B_passend, rank_per_factor scale, lauf20 vs lauf18: v20 = 0.016 vs v18 = 0.032, diff = −0.016, **p = 0.024** (signifikant — aber in die Gegenrichtung: der gemeinsame Kopf bringt scale in Welt B *weniger* ins factor subspace, nicht mehr).
- **Test 2 (PREREG):** mcc_rank gepoolt über Prior-Arme je Welt: Welt A diff = −0.006, p = 0.73; Welt B diff = +0.034, p = 0.28 — beide nicht signifikant.

## mcc_rank Mittel je Bedingung (v20 vs v18)

| factors + prior | v20 (gemeins. Kopf) | v18 (linearer Kopf) |
|---|---|---|
| uniform factors + mixed prior | 0.319 | 0.372 |
| uniform factors + uniform prior | 0.355 | 0.315 |
| Laplace factors + mixed prior | 0.277 | 0.255 |
| Laplace factors + uniform prior | 0.285 | 0.240 |
| no prior (A_keine / B_keine) | 0.088 / 0.064 | – / 0.140 |

## Fazit

Die Vorhersage aus dem PREREG ist **nicht bestätigt**: der lineare fac_head war nicht der Engpass. Ohne eigenen linearen Kopf liegt scale in Welt B signifikant *schlechter* im factor subspace (0.016 vs 0.032, p = 0.024); die Gesamt-Spearman-MCC ändert sich nicht signifikant. Das Problem mit scale in Welt B liegt also nicht am linearen Kopf, sondern tiefer (in h / im Datenpfad). no-prior kollabiert in v20 noch stärker (0.064 vs 0.140 in Welt B).
