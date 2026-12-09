# Spielzeug-Welt (03.12.2026) – Test der Idee mit bekannter Lösung

## Kernaussage

**In der Spielzeug-Welt funktioniert die Idee:** Wenn die echten Eigenschaften gleichverteilt sind und sich zwischen zwei Versionen leicht ändern, landet mit gleichverteiltem Ziel jede Eigenschaft fast sauber auf einer eigenen Achse (MCC 0,93). Mit Gauss-Ziel bleiben die Achsen gemischt (MCC 0,70). Der Vorsprung zeigt sich in **5 von 5 Seeds** (+0,18 bis +0,29).

**Die Verteilung muss zur Welt passen:** Sind die echten Eigenschaften gaussförmig, hilft das gleichverteilte Ziel nicht, es schadet sogar etwas (0,66 statt 0,72).

## Aufbau

- 5 unabhängige echte Eigenschaften, durch ein festes, stark gebogenes Zufallsnetz zu 20 Messwerten gemischt.
- Versionen: gleich (`static`) oder jede Eigenschaft um einen Laplace-Schritt verschoben (`jitter`).
- Encoder: kleines MLP, 5 Ausgänge. Loss wie bei den Bildern (Vorhersage + Verteilungsregel).
- MCC = wie gut passt jede Achse zu genau einer Eigenschaft (1 = perfekt). Lin. R² = wie viel Info insgesamt drin ist.

## Ergebnisse (5 Seeds)

| Welt | Versionen | Ziel | lin. R² | MCC |
|---|---|---|---|---|
| gleichverteilt | gleich | gleichverteilt | 0,92 | 0,82 ± 0,07 |
| gleichverteilt | wackeln | Gauss (LeJEPA) | 0,97 | 0,70 ± 0,05 |
| gleichverteilt | wackeln | **gleichverteilt (Idee)** | 0,96 | **0,93 ± 0,04** |
| Gauss | wackeln | Gauss | 0,96 | 0,72 ± 0,05 |
| Gauss | wackeln | gleichverteilt (falsch) | 0,93 | 0,66 ± 0,04 |

## Was das zeigt

1. **Gauss-Ziel: Info komplett, aber gedreht.** R² 0,96–0,97, MCC nur ~0,70. Genau wie die Theorie (Klindt, LeCun, Balestriero 2026) sagt: Bei Gauss bleibt eine Drehung offen.
2. **Passendes nicht-gaussförmiges Ziel legt die Drehung fest.** Das ist der Kern Deiner Idee, hier sauber bestätigt.
3. **Wackelnde Versionen helfen zusätzlich** (MCC 0,93 statt 0,82, R² 0,96 statt 0,92).

## Grenzen

- Die Mischung ist ein kleines Zufallsnetz, kein echtes Rendern. Bilder sind schwieriger.
- 5 Seeds, kleines Modell. Ein Bug (Laplace-Überlauf bei Seed 3) wurde gefunden und korrigiert, Seed 3 wurde neu gerechnet.

Daten: `toy_results_all.json`, Code: `jepa_subspace/toy.py --strength 1.5 --steps 2500`.
