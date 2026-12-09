# PREREG Lauf 19 — "pos_x-Rätsel" (Warteschlangenpunkt 1, Cloud CLOUD_BEFEHLE.md)

Kopie von experiments_lauf4/delta_vit.py nach experiments_lauf19/v19.py. Nur Bedingung delta_baseline. Alle Bilder werden nach dem Rendern transponiert (img.transpose(-1, -2)) — im Training (make_delta_batch) und in der Messung (render_shapes in jepa_subspace.evaluate gepatcht, nur in diesem Prozess). δ und Faktoren unverändert. Seeds 0 1 2, 5600 Schritte, --amp.

Maß: h_mlp_r2_pos_x und h_mlp_r2_pos_y (MLP probe R² auf eingefrorenem h), dazu mcc/sub_mcc wie lauf4.

Ausgänge:
- (A) Jetzt wird pos_x gelernt und pos_y nicht → die Asymmetrie hängt an der Bildachse (Architektur oder Patch-Reihenfolge).
- (B) Weiter pos_y → sie hängt am Faktor (Daten- oder δ-Pfad).

Alle 3 Runs werden berichtet, kein Abbruch wegen Zwischenständen.
