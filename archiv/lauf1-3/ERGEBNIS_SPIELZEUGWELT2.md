# Ergebnis Spielzeug-Welt 2: gemischte Verteilungen

**Kernaussage:** In einer Welt mit 3 gleichverteilten und 2 Laplace-Eigenschaften hilft die „passende Form pro Achse“ (`matched`) im Mittel **nicht** mehr als „alle Achsen gleichverteilt“ (MCC 0,74 gegen 0,76; die Streuung über die Seeds ist größer als der Unterschied). Die Form als Adresse funktioniert nur **zur Hälfte**: Meist landet eine der beiden Laplace-Eigenschaften auf einer Laplace-Achse, die andere wird in eine gleichverteilte Achse gezwungen (60 % Treffer, Zufall 40 %). Die Form selbst lernen lassen („bloß nicht Gauss“) klappt **nicht**: Es ist die schlechteste Bedingung (MCC 0,62).

| Bedingung | lin. R² | MCC | address_hits (Zufall 0,4) | Kurtosis Achsen 1–3 | Kurtosis Achsen 4–5 |
|---|---|---|---|---|---|
| `all_gauss` | **0,912 ± 0,006** | 0,687 ± 0,045 | 0,40 ± 0,22 | −0,44 ± 0,11 | −0,54 ± 0,21 |
| `all_uniform` | 0,893 ± 0,004 | **0,758 ± 0,041** | 0,10 ± 0,22 | −1,20 ± 0,02 | −1,21 ± 0,01 |
| `matched` (u,u,u,L,L) | 0,885 ± 0,020 | 0,740 ± 0,090 | **0,60 ± 0,22** | −1,19 ± 0,02 | +0,86 ± 0,16 |
| `learned_nongauss` (γ=1) | 0,742 ± 0,058 | 0,621 ± 0,087 | 0,50 ± 0,00 | +0,88 ± 2,29 | +16,3 ± 23,5 |

Mittelwert ± Std über 5 Seeds, 2500 Schritte, nur CPU. Zum Vergleich: gleichverteilt −1,2, Gauss 0, Laplace +3. MCC heißt: Wie gut passt jede Achse zu genau einer Eigenschaft (1 = perfekt). Lin. R²: Wie viel von allen Eigenschaften zusammen ist überhaupt in den 5 Achsen enthalten.

**Einordnung und Grenzen**

- Alle Bedingungen behalten fast die ganze Information (lin. R² 0,89–0,91), außer `learned_nongauss` (0,74). Der Unterschied liegt also darin, wie sauber die Eigenschaften auf die Achsen verteilt werden.
- `matched` ist sehr ungleich: Seed 2 ist mit MCC 0,89 und beiden Laplace-Eigenschaften am richtigen Platz der beste Lauf überhaupt, die anderen Seeds liegen bei 0,66–0,74. Die Laplace-Achsen erreichen nur Kurtosis ca. +0,9 statt +3. Die Regel schiebt also in die richtige Richtung, ist aber zu schwach, um die Sortierung zuverlässig zu erzwingen. Wenn eine Laplace-Eigenschaft auf einer „gleichverteilten“ Achse landet, wird sie dort einfach gleichverteilt verbogen.
- `learned_nongauss`: Die Negentropie belohnt „möglichst ungauss“, egal wie. Das Modell schummelt mit einzelnen Achsen voller Ausreißer (Kurtosis bis +107) oder (bei γ=100) mit fast zweiwertigen Achsen. Die echte Form findet es nicht. γ wurde an Seed 0 aus 1/10/100 gewählt (MCC 0,62/0,60/0,62, also kaum Unterschied).
- `all_uniform` hat nur 0,1 address_hits. Bei dieser Bedingung sind alle Achsen gleich, die Zahl ist also Zufall (1 von 10 statt erwartet 4). Mit 5 Seeds ist das noch im Rahmen.
- Grenzen: nur 5 Seeds, ein festes Regelgewicht (0,05), eine Mischfunktion je Seed, Spielzeug-Welt. Ob ein stärkeres Gewicht für die Form `matched` zuverlässiger macht, ist nicht getestet.
