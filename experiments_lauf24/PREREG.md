# PREREG Lauf 24: pos_x-Rätsel (Cloud, 07.12. 05:10, Autor freigegeben 04:52, vor dem Training)
Hypothese: Die zufällige HORIZONTALE Spiegelung in der CIFAR-Augmentierung macht den gemeinsamen Encoder links-rechts-invariant. Darum kennt h nur |pos_x| (Abstand zur Mitte), nicht pos_x.
Vorbefund (Lauf 22/23, posthoc): h linear pos_x R² 0.00, |pos_x| 0.16-0.19 (untrainiert 0.01), pos_y 0.83.
Design: v22-Code, nur baseline, 5600 Schritte, Seeds 0 1 2. Arme: none (keine Spiegelung), v (vertikal statt horizontal). Referenz h = Lauf-22-baseline s0-s4 (gleicher Code, nicht neu trainiert).
Messung (Cloud, aus ckpt, 6000/2000 Shapes, Ridge auf h): R² pos_x, |pos_x|, pos_y, |pos_y|; Invarianz-Index für h bei Spiegelung horizontal/vertikal (1 - Abstand zu gespiegelt / Abstand zu zufälligem Bild). Zusätzlich results.json h_mlp_r2_pos_x/pos_y.
Vorhersagen (gelten als bestätigt, wenn in 3/3 Seeds):
- V1 none: h linear pos_x R² > 0.3 (Referenz ~0.0).
- V2 v: h linear pos_x R² > 0.3 UND pos_y R² < 0.3 (Referenz 0.83), |pos_y| > pos_y.
- V3 Invarianz: horizontale Invarianz in none und v klar unter Referenz; vertikale Invarianz in v klar über Referenz.
Ausgang: V1+V2 -> Rätsel gelöst (Ursache = Spiegelachse der Augmentierung). Nur V1 -> Spiegelung beteiligt, Rest offen. Keins -> Hypothese falsch.
Nebenwirkung messen: CIFAR-Probe h (Spiegelung hilft CIFAR normalerweise).

## Vortest ohne Training (Cloud 05:20, bestehende Lauf-22-ckpts, flip_invariance_existing.csv)
Invarianz-Index h (1 = gespiegeltes Bild ist für h identisch), CIFAR-Testbilder:
- untrainiert: horizontal 0.96, vertikal 0.93
- baseline s0-s4: horizontal 0.996-0.997, vertikal 0.62-0.66
- split_uniform s0-s4: horizontal 0.994-0.996, vertikal 0.79-0.84
-> h hat Links-Rechts-Invarianz gelernt, Oben-Unten nicht. Auf Shapes-Bildern ist der Index nicht aussagekräftig (Farbe/Hintergrund dominieren den Abstand: alle >= 0.99).
