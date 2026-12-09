# Posthoc fac_head auf frozen Features (des Autors Idee IDEE_AUTOR_POSTHOC_DINOV2.md)

Linear head h→5, post-hoc auf eingefrorenen Features, 3 Seeds × 2000 steps. Shapes (uniform Faktoren).

## Tabelle (Mittel über 3 Seeds)

| Arm | Regel | MCC | dep (Falten) | addr |
|---|---|---|---|---|
| dino | matched | 0.394 | +0.10 | 0.17 |
| dino | uniform | 0.432 | +0.17 | 0.33 |
| dino | **noreg (MSE)** | **0.982** | −0.12 | **1.00** |
| dino | pca5 untrainiert | 0.396 | +0.75 | 0.50 |
| dino | rand5 untrainiert | 0.232 | +0.53 | 0.00 |
| ours_h | matched | 0.425 | +0.69 | 0.00 |
| ours_h | uniform | 0.420 | +0.72 | 0.33 |
| ours_h | noreg | 0.636 | +0.24 | 1.00 |
| random | (alle) | **0.02** | −0.21…+0.02 | – |

## Befund

1. **Information allein ordnet nicht:** DINOv2-Features tragen alle Faktoren (bench: pos_y 0.99), aber ohne Regel ist dep hoch (0.75 bei pca5) — die Achsen falten. Erst die Regel senkt dep.
2. **MCC auf trainiertem Head ist tautologisch** (noreg 0.98/0.64, devil4-Vorhersage bestätigt) — aussagekräftig ist der matched-vs-uniform-Kontrast bei gleicher Prozedur.
3. **Auf uniform-Shapes gewinnt uniform leicht** (0.43 vs 0.39 dino) — konsistent mit Lauf-6-Pilot auf mixed Shapes, wo matched gewann (0.34 vs 0.28). Regel muss zur echten Verteilung passen.
4. **Null-Kontrolle greift:** random-Features MCC 0.02.
