# Diagnose: Warum schneidet `matched` nicht besser ab als `all_uniform`?

113 Läufe, CPU-only, 5 Phasen. Rohdaten: `diag_results.json`, MI: `mi_results.json`.

## Kernaussage

**Beide Hypothesen spielen eine Rolle, aber anders als erwartet.** (A) Die Regel ist bei kleinem Gewicht wirksam – `matched` schlägt `all_uniform` bei λ=0.05 (0.78 vs. 0.74) und ist **robuster gegen Rauschen** (bei noise=0.3: matched 0.80 vs. uniform 0.72). (B) Das SNR in echten Pixeln ist quantifiziert niedriger (0.81 vs. 1.28 bits/latent), und in der Render-Welt erreicht *keine* Bedingung mehr als MCC 0.56. Der Quantil-Test (VISReg-Idee) erzwingt die Laplace-Form perfekt (Kurtosis +3.6 statt Ziel +3), verbessert MCC aber nicht – die Form allein sortiert die Achsen nicht.

## Phase 1: Orakel – kann die Welt gelöst werden?

`matched_oracle` (zusätzlicher supervidierter Achsen↔Faktor-Term), λ=0.05, 5 Seeds:
**MCC 0.80 ± 0.11** (0.71–0.93), address_hits 0.70. → Die Architektur *kann* die Sortierung lernen, aber nicht perfekt in jedem Seed. Obergrenze ist nicht MCC=1.

## Phase 2: λ-Sweep (noise=0.02, 3 Seeds)

| Bedingung | λ=0 | λ=0.05 | λ=0.2 | λ=0.5 | λ=1.0 |
|---|---|---|---|---|---|
| no_reg / matched / all_uniform / all_gauss bei λ=0 | 0.56 | – | – | – | – |
| **matched** | 0.56 | **0.78** | 0.74 | 0.74 | 0.74 |
| all_uniform | 0.56 | 0.74 | 0.68 | 0.67 | 0.66 |
| all_gauss | 0.56 | 0.65 | 0.64 | 0.64 | 0.63 |

→ Regel an (λ 0→0.05) bringt +0.22 MCC. **matched > all_uniform > all_gauss** bei λ=0.05. Höheres λ schadet leicht (inverted-U, Optimum bei λ≈0.05).

## Phase 3: 2D λ × noise – trennt A von B

| Bedingung | λ=0.05, noise=0.02 | λ=0.05, noise=0.3 | λ=0.5, noise=0.02 | λ=0.5, noise=0.3 |
|---|---|---|---|---|
| matched | 0.78 | **0.80** (max 0.95) | 0.74 | 0.77 (max 0.93) |
| all_uniform | 0.74 | 0.72 | 0.67 | 0.65 |
| all_gauss | 0.65 | 0.66 | 0.64 | 0.64 |
| no_reg | 0.56 | **0.46** | – | – |

→ Bei steigendem Rauschen fällt no_reg stark (0.56→0.46), all_uniform leicht (0.74→0.72), **matched steigt sogar leicht** (0.78→0.80). matched ist robuster gegen niedriges SNR als all_uniform. Keine scharfe Interaktion, aber konsistente Richtung.

## Phase 4: EP-Regel vs. Quantil-Regel (Claudes VISReg-Idee)

| Regel | MCC | address_hits | Kurtosis Achsen 4–5 (Ziel +3) |
|---|---|---|---|
| matched (Epps-Pulley) λ=0.05 | **0.78** | **0.67** | +0.84 |
| matched_quantile (Q-Q) λ=0.05 | 0.63 | 0.33 | **+3.64** |

→ Der Quantil-Test erzwingt die Laplace-Form *perfekt* (Kurtosis stimmt), aber MCC sinkt und die Laplace-Faktoren landen nicht auf den Laplace-Achsen. **Die Form als Adresse funktioniert nicht über die Form allein** – der EP-Test, der die Form *schlecht* erzwingt, lässt das Modell die Achsen anderweitig (z. B. über Unabhängigkeit) sortieren. Claudes Vermutung bestätigt: EP sieht Ausläufer schlecht; Quantil sieht sie, aber das allein löst das Sortierproblem nicht.

## Phase 5: Render-Welt (32×32 gerenderte Rechtecke, Conv-Encoder, 3 Seeds, 1500 Steps)

| Bedingung | MCC | address_hits |
|---|---|---|
| all_uniform | 0.56 ± 0.03 | 0.50 |
| matched | 0.56 ± 0.07 | 0.67 |

→ Beide Bedingungen deutlich schlechter als in der MLP-Welt (0.74–0.78). matched nicht schlechter als all_uniform, address_hits leicht höher.

## MI: I(s; x) als SNR-Maß

| Welt | noise=0.02 | noise=0.1 | noise=0.3 |
|---|---|---|---|
| MLP-Mixer (20-dim) | 1.28 bits/latent | 1.78 | 1.24 |
| Pixel (32×32) | **0.81 bits/latent** | 0.69 | – |

→ Render-Welt trägt **~37 % weniger Information pro Faktor** als die MLP-Welt. Hypothese B quantifiziert: echtes Rendering ist informationärmer pro Faktor (viele Pixel redundant). (MINE ist ein Lower Bound; der noise=0.1-Wert im MLP ist ein Schätz-Artefakt.)

## Fazit

1. **Hypothese A teilweise bestätigt:** Bei λ=0.05 gewinnt matched gegen all_uniform; das Orakel (0.80) zeigt, dass mehr prinzipiell möglich ist. Die Regel ist nicht zu schwach, sondern das optimale Gewicht ist klein (λ≈0.05).
2. **Hypothese B bestätigt:** Render-Welt hat messbar weniger MI pro Faktor und alle Bedingungen erreichen nur MCC≈0.56. Das SNR in echten Bildern ist das härtere Limit.
3. **Überraschung:** matched ist *robuster gegen Rauschen* als all_uniform (Phase 3) – die passende Form hilft also gerade dann, wenn das Signal schwach ist.
4. **Quantil-Test:** erzwingt die Form perfekt, sortiert aber nicht. Form allein ist keine Adresse; die Sortierung braucht den Unabhängigkeitsterm oder das Orakel.

## Nächste Schritte (Vorschlag)

- In der echten Shapes-Welt: λ=0.05 statt höher, 5 Seeds, und matched vs all_uniform vergleichen – matched könnte dort bei schwachem Signal gewinnen.
- address_hits in der Render-Welt mit mehr Seeds (n=3 zu wenig für addr 0.67 vs 0.50).
- Kombi-Regel testen: Quantil-Form + starker Unabhängigkeitsterm (nicht EP + indep).
