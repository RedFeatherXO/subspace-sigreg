# PREREG Lauf 8 Stufe 0 (vor Start niedergeschrieben, gegen Fishing)

## Frage
Gibt es ein Regime (λ, Regel-Start), in dem h_mlp_r2_pos_y über Seeds konsistent positiv bleibt UND die Regel die Schubladen sortiert (sub_mcc hoch, dep niedrig)?

## Design
- 2D-Sweep: λ ∈ {0.01, 0.05, 0.2} × reg_start ∈ {0, 500, 2000} = 9 configs × 1 Seed × 2000 steps, mixed Shapes, delta_baseline-Grundgerüst (mixed_vit.py).
- Trajektorien alle 250 steps loggen: h_posy, sub_mcc, dep, kurt.

## Auswertekriterien (vorher festgelegt)
1. Entscheidende Metrik: h_mlp_r2_pos_y am Ende (Nordstern-Messgröße).
2. "Inneres Optimum" nur wenn h_posy hoch UND (sub_mcc ≥ 0.30 ODER dep ≤ 0.5) — beides, nicht nur eines.
3. Negativresultat (kein solches Regime) wird ebenso dokumentiert und entscheidet Stufe 1 vs 2.
4. 1 Seed hier; bei klarem Signal → Pilot mit 3 Seeds zur Bestätigung.
