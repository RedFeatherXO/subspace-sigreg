# Archiv (verschoben am 05.12. um 18:10 von Cloud, nichts gelöscht)

Die alten Pfade stehen in verschoben.txt (eine Zeile je Datei oder Ordner, relativ zum Projektordner).

## ungueltig/ - falsch, leer oder doppelt. Nicht als Ergebnis verwenden.
- results_v1_kollaps/: erster Versuch von Lauf 1, Kollaps durch den Summen-Fehler im Vorhersage-Loss.
- results_fp32_abgebrochen/: Lauf 1 in fp32, zu langsam, abgebrochen.
- results_smoke/, results_shapes_smoke/, results_v3_smoke/: Kurztests ohne Aussage.
- Schubladen_Lauf4/5/6/6_pilot/7/9.html, Schubladen_Lauf11.html, Schubladen_Scale.html: leer. make_schubladen.py setzte Nullen statt Daten ein.
- make_schubladen.py: das Skript, das diese leeren Berichte erzeugt.
- lauf18_v18_nodelta_fassung1.py: Lauf-18-Skript Fassung 1, ersetzt durch experiments_lauf18/v18.py.
- experiments_lauf16/: exakte Kopie von Lauf 6 Seed 0 und 1 (gleiche Seeds, gleiche Schritte, bitgleiche Werte).
- cloud_export/: Übertragungs-Archiv für das Dashboard.

## lauf1-3/ - gültig, aber alt (Lauf 1 bis 3 und Spielzeugwelten)
- results/ (Lauf 1), results_shapes/ (Lauf 2), results_v3_pilot/ und results_v3_js005/015/030/ (Lauf 3), posthoc/ (Nachmessung Lauf 1), AUSWERTUNG*.md, ERGEBNIS_SPIELZEUGWELT*.md, Schubladen_Lauf2.html und Schubladen_Lauf3_Pilot.html (echte Berichte), supervised_upper_bound.json, toy*_results*.json.
- Hinweis: experiments_bench/bench_pretrained.py und posthoc_dino.py nennen results_v3_pilot/ als Voreinstellung. Für einen neuen Aufruf den Pfad auf archiv/lauf1-3/ setzen.

## auftraege/ - erledigt oder ersetzt
- AUFTRAG_AUFSEHER.md und ERGAENZUNG_AUFSEHER_LIVENESS.md (Aufseher abgeschaltet), AUFTRAG_GITHUB_SPIEGEL.md (Spiegel läuft weiter), AUFTRAG_SPIELZEUGWELT2.md, CLAUDE.md (alter Lauf-3-Auftrag; an der Wurzel liegt eine neue CLAUDE.md, deshalb steht sie nicht in verschoben.txt).
