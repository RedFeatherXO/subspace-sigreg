# Auswertung Nachtlauf 03.12.2026 – Unterräume mit eigener Verteilung

## Kernaussage (BLUF)

- **Die Verteilungsregel greift zuverlässig.** Der `split_uniform`-Unterraum ist in allen 3 Seeds gleichverteilt (Kurtosis −1,17 ± 0,01, Ziel −1,2).
- **Die These bekommt schwache Unterstützung.** Mit eigener Regel landet mehr Faktor-Info im Unterraum, mit gleichverteilten Achsen am meisten und am stabilsten. Die Abstände sind aber klein.
- **Saubere Faktor-Achsen gibt es noch nicht.** Absolute Werte sind niedrig (MIG ≈ 0,01). Position wird in keiner Bedingung gelernt.
- **Preis:** Beide Split-Varianten kosten ca. 5 Punkte CIFAR-Probe (64,1 % → 58,7 %).

## Zahlen (Mittelwert ± Std über 3 Seeds, Einzelwerte in eckigen Klammern)

| Metrik | baseline | split_gauss | split_uniform |
|---|---|---|---|
| Unterraum R² | 0,059 ± 0,011 | 0,095 ± 0,027 | **0,115 ± 0,009** [0,119 0,121 0,105] |
| Unterraum DCI-C | 0,121 ± 0,015 | 0,145 ± 0,036 | **0,159 ± 0,039** |
| Unterraum DCI-D | 0,429 ± 0,050 | **0,527 ± 0,100** | 0,503 ± 0,045 |
| Unterraum MIG | 0,008 ± 0,004 | 0,011 ± 0,007 | **0,015 ± 0,005** |
| Gesamt-z MIG | 0,002 ± 0,002 | 0,008 ± 0,003 | **0,013 ± 0,005** |
| Unterraum Kurtosis | −0,06 | −0,30 | **−1,17** |
| CIFAR-Probe | **64,1 % ± 1,1** | 58,7 % ± 0,3 | 58,7 % ± 0,6 |
| Shapes R² gesamt | 0,404 | 0,416 | 0,425 |
| R² pos_x / pos_y | ≈ 0 / 0,08 | ≈ 0 / 0,03 | ≈ 0 / 0,03 |

Konsistenz pro Seed: `split_uniform` > `split_gauss` beim Unterraum-R² in 3/3 Seeds, aber bei Seed 1 und 2 nur knapp. Gesamt-MIG uniform > baseline in 3/3, uniform > gauss in 2/3.
Grafik: `results/summary.png`, alle Werte: `results/summary.csv`.

## Was die Zahlen bedeuten

1. **Verteilung als Werkzeug funktioniert technisch.** Die achsenweise Regel formt den Unterraum genau wie gewünscht.
2. **Gleichverteilt vs. Gauss:** Die Richtung passt zum ICA-Argument (nicht-gaussförmige Achsen sind identifizierbar). Der Effekt ist mit 3 Seeds aber nicht sicher von Rauschen zu trennen.
3. **Position fehlt überall.** Wahrscheinliche Ursache: Der gemeinsame Encoder lernt durch die Crop-Augmentierung bei CIFAR Translationsinvarianz. Die Unterraum-Regel ist zu schwach, um das zu überstimmen.
4. **Der Unterraum füllt sich mit Farbe und Hintergrund** (R² hue 0,35, bg 0,23), nicht mit Geometrie.

## Grenzen

- Kleines Modell (ViT 192/6), nur 5.600 Schritte, 32×32 Pixel.
- Nur lineare Metriken. Nichtlinear kodierte Info wird nicht gesehen.
- 3 Seeds. Für kleine Effekte zu wenig.
- Erster Lauf hatte einen Bug (Vorhersage-Loss summiert statt gemittelt → Kollaps, `results_v1_kollaps`). Alle Zahlen oben stammen aus dem korrigierten Lauf.

## Nächste Schritte (Vorschlag)

1. **Konflikt entfernen:** Gleiches Experiment nur mit Shapes (ohne CIFAR). Zeigt, ob die Regel allein Faktor-Achsen erzeugt.
2. **Schwache Supervision nach Locatello:** Views von Shapes, die sich nur in 1–2 Faktoren unterscheiden.
3. **Gewicht der Unterraum-Regel erhöhen** (`fac_weight`, `indep_weight`) und 5 Seeds.
4. **Nichtlineare Probes** (kleines MLP) zusätzlich zu den linearen.
