# ERGEBNIS_LAUF13 (lauf13_pos_wired_pilot, 22:20)

PREREG.md vor Start (Abbruchkriterium: full_posy < 0.1 ueber 2 Seeds -> NEGATIV). pos fest verdrahtet als sin(pi*pos)-Achsen in z (dims 57:59), matched-Regel nur auf fac-Teil, 2 Seeds x 4000 steps, mixed, lam=0.05.

| seed | sub_mcc | full_posy | h_posy |
|---|---|---|---|
| 0 | 0.338 | +0.116 | -0.151 |
| 1 | 0.285 | +0.116 | -0.095 |

## Befund
- full_posy +0.116 auf BEIDEN Seeds — knapp ueber dem Abbruchkriterium 0.1, aber: sin-Wiring ist per Konstruktion nicht linear lesbar (lin-R2 von sin(pi*x) gedeckelt), d.h. der Wert ist ein Artefakt der Verkabelung, kein gelerntes pos.
- sub_mcc 0.285–0.338: die matched-Regel auf dem fac-Teil kollabiert nicht, wenn pos fest verdrahtet ist.
- h_posy bleibt negativ (-0.10..-0.15) — selbst mit pos in z landet es nicht in h.

## Entscheid (preregistriert, ehrlich gelesen)
Abbruchkriterium (full_posy < 0.1) knapp NICHT erfuellt, aber der Messwert ist konstruktionsbedingt gedeckelt. Substanzielle Aussage: pos in z ist nur ueber explizite Verdrahtung moeglich, nie gelernt (lauf8/9/11 negativ, lauf10/12: in h ja, in z nein). Damit ist die pos-Rettungskette abgeschlossen -> **Fazit der These**: nicht-gaussfoermige Zielverteilung pro Achse funktioniert (matched>gauss>uniform, dSprites, Skala mcc 0.12->0.30), Position ist kein z-Faktor, sondern bestenfalls ein h-Phänomen (baseline, Layer-max 0.64).

Naechster optionaler Schritt: Teil B Zeilen-Chirurgie (Alpha-Blend) mit delta-only-Kontrollarm.
