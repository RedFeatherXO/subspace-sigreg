# Auswertung Lauf 2 – nur Formen (03.12.2026)

## Kernaussage (BLUF)

- **Ohne CIFAR lernt das Modell gar keine Position, auch nicht im Inneren (h).** In Lauf 1 war die Oben-unten-Position in h noch da (0,91). Die CIFAR-Ausschnitte haben also räumliches Hinschauen erzwungen, ohne sie fehlt der Anlass.
- **Training macht die Geometrie sogar schlechter als ein untrainiertes Netz.** Form-Erkennung in h: untrainiert 86 %, trainiert 46–48 %. Größe: 0,78 → 0,64.
- **Die Regel formt die Wolke, nicht den Inhalt.** Bei C sind die 6 Schubladen perfekt gleichverteilt (Kurtosis −1,20), aber zu 98 % aus den anderen Schubladen vorhersagbar: gefaltete Farbe und Hintergrund.
- **Gleichverteilt vs. Gauss: kein Vorsprung.** Bei keinem Maß liegt C über den 3 Seeds vor B.

Grund für alles: Zwischen den Versionen eines Bildes ändert sich nur Rauschen. Das Modell muss sich also nur merken, was jedes Bild eindeutig macht, und dafür reicht Farbe.

## Zahlen (Mittel über 3 Seeds, MLP = nichtlinear ablesbar)

| | untrainiert | A baseline | B Gauss | C gleichverteilt |
|---|---|---|---|---|
| Position x / y in h (MLP-R²) | ≈ 0 / ≈ 0 | ≈ 0 / ≈ 0 | ≈ 0 / ≈ 0 | ≈ 0 / ≈ 0 |
| Größe in h (MLP-R²) | 0,78 | 0,64 | 0,64 | 0,64 |
| Form in h (3 Klassen) | 86 % | 46 % | 48 % | 48 % |
| Unterraum R² linear | – | 0,025 | **0,154** | 0,130 |
| Unterraum MIG | – | 0,004 | **0,018** | 0,015 |
| Farbton / Hintergrund im Unterraum (MLP) | 0,93 / 1,00 | 0,89 / 0,86 | 0,99 / 0,99 | 0,98 / 0,99 |
| Schublade aus den anderen vorhersagbar | 0,95 | 0,78 | 0,98 | 0,98 |
| beste Einzel-Schublade für Farbton (ρ²) | 0,17 | 0,03 | 0,13 | 0,16 |
| Kurtosis Unterraum | +0,88 | −0,25 | −0,33 | **−1,20** |

Vergleich Lauf 1 (mit CIFAR): Position y in h 0,84–0,91, Form in h 67–72 %. Sonst ähnliches Bild.

## Was wir daraus lernen

1. **Die Versionen bestimmen den Inhalt.** Was zwischen zwei Versionen gleich bleibt und Bilder unterscheidet, wird gelernt – und nur das Billigste davon.
2. **Die Verteilungsregel bestimmt nur das Format.** Ein Netz kann jede Form herstellen, indem es faltet. Der lineare Unabhängigkeitstest merkt das nicht (max. Korrelation 0,09).
3. **6 Schubladen für 5 stufenlose Eigenschaften war ein Designfehler.** Die 6. Schublade musste mit Erfundenem gefüllt werden.

## Konsequenz für Lauf 3

- **Versionen wackeln:** Jede Eigenschaft ändert sich zwischen zwei Versionen um einen Laplace-verteilten Schritt (meist kaum, manchmal mehr). Dann wird Falten teuer, und Position wird gebraucht.
- **Unterraum linear aus h**, damit nichts gefaltet werden kann.
- **5 Schubladen** für 5 Eigenschaften.
- **Stärkerer Unabhängigkeitstest** (Schublade aus den anderen vorhersagen).
- **Kontrollen und 5 Seeds.**
- **Vorab-Tests:** Spielzeug-Welt mit bekannter Lösung, Obergrenze (direktes Training auf Position), kurzer GPU-Pilot.

Quellen: `results_shapes/*/results.json`, `posthoc/posthoc_results_shapes.json` (Prüf-Agent), Vergleich `posthoc/posthoc_results.json`.
