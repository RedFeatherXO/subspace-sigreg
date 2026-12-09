# ERGEBNIS LAUF 19 — "pos_x-Rätsel": transponierte Bilder (Warteschlangenpunkt 1), 5.600 Steps, 3/3 Runs

Begriffe nach BEGRIFFE.md. PREREG: experiments_lauf19/PREREG.md. Kopie von experiments_lauf4/delta_vit.py; nur delta_baseline; alle Bilder nach dem Rendern transponiert (Training + Messung); δ und Faktoren unverändert. 0 Tracebacks.

## Maß: MLP probe R² auf h (h_mlp_r2_pos_x / h_mlp_r2_pos_y)

| Seed | pos_x | pos_y |
|---|---|---|
| 0 | −0.029 | **0.941** |
| 1 | −0.022 | **0.935** |
| 2 | +0.050 | **0.975** |

## Ausgang: B

Auch mit transponierten Bildern wird **pos_y** gelernt (R² ≈ 0.94–0.98), pos_x nicht (≈ 0). Die Asymmetrie hängt also **nicht an der Bildachse** (Architektur/Patch-Reihenfolge), sondern am Faktor selbst bzw. am δ-Pfad (Daten- oder δ-Pfad). Ausgang A widerlegt.
