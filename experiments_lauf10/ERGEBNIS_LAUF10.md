# ERGEBNIS_LAUF10 (ideenmotor [NEXT] lauf10_posthoc_probes, eval-only, 18:22)

PREREG.md vor Start. ckpts: v7_night (dSprites, 5 Seeds) + v9_10k (mixed+matched, 3 Seeds); v4/v5 night ohne ckpt.pt. N=8000, MLP epochs 150.

## Antwort auf die PREREG-Frage: Position ist in h vorhanden, geht aber zwischen h und z verloren

**v9_10k mixed+matched (3 Seeds, seed-stabil):**
- h_mlp_pos_y ≈ 0 (−0.001 / −0.058 / +0.055) — MLP auf rohem h findet pos_y nicht
- **h_pca_lin_pos_y = 0.542 / 0.496 / 0.554** — in den Top-5-PCA-Achsen von h ist pos_y klar linear kodiert
- z_lin_pos_y ≈ 0.01, FFT pos_y-Sweep auf z: argmax_hit 0.00 — in z komplett weg
- pos_x ebenso: h_pca nicht gemessen, z_lin_pos_x ≈ 0.007; scale in h und z stark (0.54–0.64)

**v7_night dSprites (5 Seeds, seed-variabel):**
- h_mlp_pos_y 0.65 / 0.38 / −0.10 / −0.06 / 0.71 (Mittel ~0.29, Streuung gross); z_lin_pos_y 0.02–0.42
- FFT pos_y in z: argmax_hit 0.03 / 0.27 / 0.03 / 0.00 / 0.53 — nur einzelne Seeds
- shape/scale in h UND z stark (0.66–0.97); orientation in z ≈ 0 (nicht kodiert)

## Befund (praeregistriert)
1. **Verdraengung lokalisiert: h -> z (Projektor + Unterraum-Regel), nicht Backbone.** Auf mixed+matched @10k ueberlebt pos_y als PCA-Achse in h (R² ~0.5), verschwindet aber vollstaendig in z.
2. Auf dSprites ist pos_y in h seed-instabil — externe Daten bestaetigen: pos ist der fragile Faktor.
3. Form/Scale sind robust in h und z; Position ist der Faktor, den die Verteilungsregel am staerksten stoert — konsistent mit Lauf-3-Diagnose ("Wackeln verdraengt Position") und Lauf-8/9-Negativresultaten.

## Konsequenz
- Stufe 2 POSITION_RETTEN: Posthoc-Route auf h (PCA/linear auf h statt z) liefert pos_y R² ~0.5 auf mixed — Position ist rettbar aus h, nicht aus z.
- Naechster GPU-Schritt: Skalierung 20:00 (Cron 28d1659b, experiments_scale/ vorbereitet).
