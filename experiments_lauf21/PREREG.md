# PREREG Lauf 21: Exklusive Fächer durch Unabhängigkeit zwischen Fach-Teil und freiem Teil (Cloud, 06.12. 10:05, vom Autor freigegeben)

Frage: Werden die Fach-Dimensionen exklusiv, wenn der freie Teil von z unabhängig vom Fach-Teil sein muss? Kommt dabei die Größe zurück?
Design: v21.py = v18.py (linearer Kopf, 5 Fach-Dimensionen, unconditioned predictor, 5600 Schritte) + cross_independence_reg(zf, zr) mit eigenem Gewicht (--cross_w, Einheit indep_weight). Unabhängige Prüfung (Agent) eingearbeitet: ausgewogene Projektionen, 4 Permutationen, eigenes Gewicht, dcor-Messung, zf_std, MLP R² Größe aus h.
Schritt 1 Gewichts-Sweep: B_passend und A_passend, Seed 0, 1000 Schritte, cross_w 0 / 1 / 10 / 30. Cloud wählt das Gewicht: das kleinste, bei dem dcor_zf_zr klar sinkt und kein Run instabil wird.
Schritt 2 Hauptlauf: A_passend, A_gleich, B_passend, B_gleich, B_keine, Seeds 0-4 (25 Runs). Vergleich: Lauf 18.
Manipulations-Check (Hauptkriterium): dcor_zf_zr klar unter Lauf 18; mlp_r2_free_hue und mlp_r2_free_bg unter 0.3, während mlp_r2_fac_hue/bg >= 0.9 bleiben, in mindestens 4 von 5 Seeds.
Wächter: keine nicht-endlichen Runs; zf_std nicht nahe 0.
Vorhersage Größe (vorab): Welt B unverändert (Spearman < 0.1), weil Größe dort im Bild kaum sichtbar ist (typisch 0.3-0.5 Pixel Änderung). "Größe kommt zurück" nur bei Spearman >= 0.3 in mindestens 4 von 5 Seeds. Welt A ist der Ort, an dem Größe sich ändern könnte.
Alle Runs werden berichtet.
