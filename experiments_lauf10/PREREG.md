# PREREG Lauf 10 (ideenmotor [NEXT] lauf10_posthoc_probes, 17:13) — eval-only, kein Training

## Frage (Stufe 2 POSITION_RETTEN)
Ist Position (pos_y) im Backbone h vorhanden, wird aber durch Projektor/Unterraum-Regel aus z verdraengt?
Anker: Lauf 4 h_posy +0.96 (uniform Shapes), Lauf 9 h_posy -0.10 (mixed+matched @10k), fft_own: pos nicht spektral in z.

## Design
Bestehende ckpts, je Seed: results_v4_night (delta_baseline uniform Shapes), results_v5_long (@10k), results_v7_night (dSprites), results_v9_10k (mixed+matched). Je ckpt auf passendem Datensatz (~20k samples):
- h (letzte Backbone-Schicht) und z: MLP-R2 + linear-R2 pro Faktor (pos_x/pos_y/scale/hue/bg bzw. dSprites-Latenten)
- PCA-Topachsen von h: Korrelation mit pos_y
- FFT-Spektrum pro z-Achse (pos_y-Sweep, Zielfrequenz)

## Auswertekriterien (vorher festgelegt)
1. Entscheidend: h_mlp_r2_pos_y vs z_lin_r2_pos_y je ckpt — Lokalisierung, wo pos verschwindet (h ja / z nein = Verdrängung durch Projektor/Regel).
2. Vergleich nur innerhalb gleicher Daten/Regime (devil4: kein Fishing über Regime hinweg).
3. Negativresultat (pos nirgends in h bei mixed/dSprites) wird dokumentiert -> danach Skalierung 20:00.
