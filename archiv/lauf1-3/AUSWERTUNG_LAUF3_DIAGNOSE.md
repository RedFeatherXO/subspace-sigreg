# Auswertung Lauf 3 – Diagnose-Nacht (03.12.2026)

## Kernaussage

- **Wackeln bringt keine Position, im Gegenteil.** Je stärker die Versionen wackeln, desto weniger Position lernt das Modell (Baseline, Position y im Backbone: 0,31 → −0,14 → −0,25).
- **Wackeln hilft aber an anderer Stelle:** Form und Größe bleiben voll erhalten (Form 100 %, Größe 0,96–0,97; Lauf 2: 46 % / 0,64), und die gleichverteilten Schubladen falten weniger (0,53–0,73 statt 0,98 in Lauf 2).
- **Deine Idee wirkt in jeder Wackel-Stärke:** Gleichverteilte Schubladen sind sauberer sortiert als die Baseline (MCC 0,25–0,36 gegen 0,20–0,29) und falten deutlich weniger.
- **Empfehlung Lauf 4:** Vorhersage mit bekannter Bewegung (wie LeWorldModel). Stärkeres Wackeln ist nicht der Hebel für Position.

## Zahlen (je 2 Seeds, 5.600 Schritte, Mittelwert)

| Wackel-Stärke | Bedingung | Position y in h | Position x in h | Größe in h | Form in h | MCC Unterraum | Falten |
|---|---|---|---|---|---|---|---|
| 0,05 | baseline | **0,31** | −0,05 | 0,97 | 100 % | 0,20 | 0,86 |
| 0,05 | gleichverteilt | −0,13 | −0,20 | 0,96 | 76 % | 0,25 | **0,67** |
| 0,15 | baseline | −0,14 | −0,08 | 0,97 | 100 % | 0,29 | 0,96 |
| 0,15 | gleichverteilt | −0,32 | −0,28 | 0,96 | 100 % | **0,36** | 0,71 |
| 0,30 | baseline | −0,25 | −0,21 | 0,97 | 100 % | 0,23 | 0,97 |
| 0,30 | gleichverteilt | −0,36 | −0,31 | 0,95 | 100 % | 0,33 | **0,62** |

Position: MLP-R² (≤ 0 heißt: nichts drin). Falten: wie gut sich eine Schublade aus den anderen vorhersagen lässt (hoch = gefaltet). Kurtosis der gleichverteilten Schubladen überall −1,15 bis −1,25.

## Warum Wackeln die Position verdrängt

Der Vorhersage-Loss verlangt: beide Versionen gleich abbilden. Bewegt sich die Form zwischen den Versionen, lernt das Modell, Bewegung zu **ignorieren**. Bei Farbe passiert das nicht, obwohl sie genauso stark wackelt: Eine kleine Farbänderung ändert die Pixel sanft, das Netz kann Farbe leicht stufenlos abbilden. Eine kleine Verschiebung ist für einen Transformer, der über alle Patches mittelt, schwer stufenlos abzubilden – also wird sie weggelassen. Farbe, Größe und Form reichen für die Streuung.

Der Obergrenzen-Test zeigt: Wenn das Modell die Antworten bekommt, lernt es Position perfekt (R² 0,99). Es fehlt also nicht die Fähigkeit, sondern der Grund.

## Empfehlung für Lauf 4

**Vorhersage mit bekannter Bewegung:** Der Predictor bekommt zusätzlich, *um wie viel* sich jede Eigenschaft verändert hat (δ), und muss daraus die zweite Version vorhersagen: z' ≈ P(z, δ). Das geht nur, wenn z die Position kennt. So arbeiten LeWorldModel und V-JEPA 2-AC mit Roboteraktionen. Für einen Roboter ist das natürlich: Er kennt seine eigene Bewegung.

Zweiter, einfacherer Versuch: **Farbe stärker wackeln lassen als Position**, damit Farbe als Abkürzung weniger taugt.

## Nebenergebnis CC3 (experiments_diag, Spielzeug-Welten, CPU)

- Passende Form pro Achse war dort bei kleinem Regelgewicht leicht besser als „alle gleichverteilt“ (MCC 0,78 gegen 0,74) und robuster gegen Rauschen. Achtung: nur 3 Seeds, und CC2 sah mit 5 Seeds das Gegenteil (0,74 gegen 0,76). Beides liegt im Rauschen.
- Der Quantil-Test erzwingt die Laplace-Form sauber (Kurtosis +3,6), sortiert die Achsen aber nicht besser. **Form allein ist keine Adresse.**
- In einer einfachen Pixel-Welt erreicht keine Bedingung mehr als MCC 0,56. Bilder sind deutlich schwerer als die MLP-Welten.

## Grenzen

Nur 2 Seeds je Einstellung, nur Baseline und gleichverteilt. Die Position-Werte sind deutlich, die MCC-Unterschiede klein.
