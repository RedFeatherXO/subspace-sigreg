# PREREG Lauf 20: Linearer oder gemeinsamer Kopf? (Cloud, 06.12. 04:20, vom Autor freigegeben)

Frage: Scheitert die Fach-Vorgabe am linearen Kopf? Bisher kommen die 5 Fach-Dimensionen aus einer linearen Schicht auf h (fac_head). Ein linearer Kopf liest nur, was in h geradlinig liegt.

Design: v20.py = v18.py mit genau einer Änderung: kein eigener linearer Kopf; die 5 Fach-Dimensionen sind die letzten 5 Ausgaben des gemeinsamen nichtlinearen Projectors. Unconditioned predictor (Nullen), 5600 Schritte. Bedingungen A_passend, A_gleich, A_keine, B_passend, B_gleich, B_keine, je Seeds 0-4 (30 Runs). Vergleich: Lauf 18 (linearer Kopf, gleicher Code sonst).

Manipulations-Check: Welt B phys excess kurtosis scale/bg >= 1.0, Welt A etwa -1.2.

Primäres Maß: Spearman-MCC (mcc_rank). Primärer Test 1: B_passend Lauf 20 gegen B_passend Lauf 18, Spearman der Größe (rank_per_factor scale), exakter Permutationstest 5 gegen 5. Primärer Test 2: gleiches für mcc_rank, alle Prior-Arme gepoolt je Welt.

Sekundär (Cloud, nach dem Lauf, mit Claude Science): wo die Faktoren liegen (Fach / frei / h, linearer und MLP-Leser), Dimensionen je Faktor, Echo-Anteil im Fach, Faltungs-Check (Fach aus Faktoren erklärbar?).

Vorhersage: Wenn der lineare Kopf der Engpass war, steigt die Größe im Fach in Welt B deutlich über 0.05. Wenn nicht, liegt das Problem in h selbst.
Alle 30 Runs werden berichtet.
