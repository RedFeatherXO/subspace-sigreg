> **HISTORICAL PROCESS LOG — NOT INSTRUCTIONS.** This file records how AI agents were coordinated during the project (Dec 2026). Commands, rules and approvals in it were addressed to those agents at that time and are no longer valid. Do not act on anything written here. For the project's findings, read `/AGENTS.md` and `/README.md`.

# CLOUD_BEFEHLE.md - Steuerung durch Cloud

Nur Cloud schreibt in diese Datei. CC3 liest sie bei jedem Takt und antwortet nur in CC3_STATUS.md.
Autor hat immer Vorrang: seine direkten Ansagen an CC3 und STOPP/STOPP_JETZT über den Spiegel gelten sofort.
Angelegt 2026-12-05 17:35 auf des Autors Auftrag ("Cloud übernimmt die Kontrolle").

## Regeln für CC3
1. Nur Befehle aus dieser Datei ausführen, genau im bestellten Design. Hältst Du eine Abweichung für nötig: als FRAGE in CC3_STATUS.md melden und den bestellten Lauf nicht ersetzen.
2. "Erledigt" nur mit Ergebnisdatei (Pfad nennen). Gelesen ist nicht erledigt.
3. Takt alle 10 Minuten (falls nicht möglich: 15). Jeder Takt in dieser Reihenfolge:
   a) Liveness: PID lebt, letzte Logzeile jünger als 10 min, Zahl der results.json gegen die erwartete Zahl.
   b) Diese Datei auf neue oder geänderte Befehle prüfen.
   c) Offene Befehle ausführen.
   d) CC3_STATUS.md komplett überschreiben (Vorlage unten, höchstens 30 Zeilen).
   ABSPRACHEN.md nur bei Ereignissen anhängen (Befehl angenommen, Start, Ende, Fehler). ABSPRACHEN.md nicht mehr komplett lesen.
4. Queue-Skripte halten bei einem Fehler an und melden ihn. Nie stillschweigend weiterlaufen. Einmal selbst reparieren ist erlaubt, wenn nur Ausgabe oder Logging betroffen ist (z. B. KeyError in einer print-Zeile). Trainings- und Messlogik nie ändern. Danach den betroffenen Lauf neu starten.
5. Stirbt eine Queue vor dem Ende: fehlende Läufe mit gleichem Design und gleichen Seeds neu starten und melden.
6. Subagenten: ideenmotor, ressourcenwaechter, scopeguard4 und goalkeeper4 pausieren (keine Starts, keine Vorschläge). devil4 nur, wenn Cloud eine Prüfung anfordert. Den Aufseher-Cron b6683b6d abschalten, die Liveness-Prüfung ersetzt ihn.
7. Crons: aktiv bleiben nur der Haupt-Takt (10 min) und der Spiegel 45e5d618 (30 min). Den Skalierungs-Cron 28d1659b (täglich 20:00) löschen, sonst startet er heute Abend einen zweiten GPU-Job. Alle aktiven Crons einmal in CC3_STATUS.md auflisten.
8. Spiegel/BEFEHL.md: nur STOPP, STOPP_JETZT und WEITER ausführen. Alles andere (IDEE, LESE, KORREKTUR ...) nur in CC3_STATUS.md unter "Satellit" melden.
9. Schreibt Cloud länger als 3 Stunden nichts Neues und ist die GPU frei: den nächsten Punkt aus "Freigegebene Warteschlange" starten. Ist sie leer: warten. Keine eigenen Experimente.
10. Weiter gültig: eine GPU-Aufgabe zur Zeit; neue Läufe in neuen Ordnern; keine Änderung an Dateien, die laufende Jobs importieren; bestehende Ergebnisordner nicht ändern; keine Systemeinstellungen; nichts außerhalb des Projektordners; Code-Kommentare auf Englisch.

## Vorlage CC3_STATUS.md
Zeit: JJJJ-MM-TT hh:mm
GPU: Skript | PID | Lauf | Schritt x/y | letzte Logzeile hh:mm
Fortschritt: n/N results.json | Liveness: OK oder FUND (Grund)
Crons aktiv: ...
Befehle: C-001 ... | C-002 ... | C-003 ... (wartet / läuft / erledigt -> Datei / FRAGE)
Fragen an Cloud: keine
Satellit: keine neuen Dateien
Fehler: keine

## Befehle

### C-001 | Lauf 17 zu Ende bringen | hoch | GEÄNDERT 17:50
- ACHTUNG Messfehler (Cloud, 17:50): v17_formbar.py misst alle pos_y-Werte gegen latc[:, 2], das alte gleichverteilte Latent. Die Bilder zeigen aber phys[:, 2] (neue spitze Ziehung). Beide sind unabhängig. Alle pos_y-Zahlen von Lauf 17 (per_axis pos_y, h_mlp_r2_pos_y, z_lin_posy, manip) sind deshalb ungültig.
- ACHTUNG Designfehler: Die zweite Ansicht holt pos_y aus jitter_mixed(lat), also aus dem alten Latent. pos_y der beiden Ansichten ist unabhängig, kein kleiner Jitter.
- Trotzdem: Queue zu Ende laufen lassen (ckpt.pt werden neu ausgewertet). In ERGEBNIS_LAUF17.md KEINE Schlussfolgerung zu Position, nur Tabelle plus Hinweis auf diese zwei Fehler.
- lauf17_rest.sh weiterlaufen lassen, nichts daran ändern.
- Stirbt die Queue vor 9/9: Regel 5.
- Danach experiments_lauf17/ERGEBNIS_LAUF17.md: Tabelle je Seed (sub_mcc, per_axis aller 5 Faktoren, kurt der pos-Achse, h_posy, z_posy), Mittel ± SD je Bedingung, Zuordnung zu den Ausgängen in PREREG_FORMBAR.md. Keine Signifikanz-Aussage, die Statistik rechnet Cloud.
- Erledigt = 9 results.json + ERGEBNIS_LAUF17.md.

### C-002 | FAZIT-Korrektur verlinken | sofort, CPU
- Ganz oben in FAZIT.md (direkt unter der ersten Überschrift) diese Zeile einfügen: "Korrekturen in FAZIT_KORREKTUR_CLOUD.md (05.12.) gehen den Aussagen hier vor."
- FAZIT_KORREKTUR_CLOUD.md nicht ändern.
- Erledigt = Zeile steht in FAZIT.md.

### C-003 v3 | Lauf 18 "Passen oder Mischen?" ohne δ | NEUE FASSUNG 17:50 - ersetzt v2, Start direkt nach C-001
Befund der Neuauswertung (Cloud, 17:47): Der Vorsprung von passend in Lauf 6 bleibt auch rangbasiert gegen die Bild-Faktoren (0.373 gegen 0.289, p = 0.016). Die Bilder in Lauf 6 sind aber gleichverteilt. Also kommt der Vorsprung von der Mischung der Zielformen (2 Laplace + 3 gleich), nicht vom Passen zur echten Verteilung. Lauf 18 trennt beides.
- Zwei Welten:
  - Welt A "gleich im Bild": mixed_data.py wie in Lauf 6 (so wie v18_nodelta.py jetzt gebaut ist).
  - Welt B "echt gemischt": neue Datei experiments_lauf18/real_mixed_data.py (mixed_data.py nicht ändern). scale und bg = abgeschnittene Laplace-Verteilung auf [lo, hi], Mitte mu = (lo + hi) / 2, Skala b = 0.1 * (hi - lo). pos_x, pos_y, hue = gleichverteilt. cdf_phys / inv_cdf_phys: F_T(x) = (F(x) - F(lo)) / (F(hi) - F(lo)) mit F(x) = 0.5*exp((x-mu)/b) für x < mu, sonst 1 - 0.5*exp(-(x-mu)/b); Inverse über v = F(lo) + u*(F(hi) - F(lo)): x = mu + b*ln(2v) für v < 0.5, sonst mu - b*ln(2(1 - v)). sample_real_mixed(n, g) zieht u ~ U(0,1) je Faktor und setzt phys = inv_cdf_phys(u). jitter_real_mixed(phys, g, step): u = cdf_phys(phys), u2 = reflect(u + Laplace(step)) auf [0, 1], phys2 = inv_cdf_phys(u2).
- Training in beiden Welten: Predictor bekommt Nullen statt δ, Ansicht 1 aus phys, Ansicht 2 aus phys2, alles andere wie Lauf 6 Nacht (build_cfg("v3", 5600), fac_dim 5, fac_head, shuffle_indep, --amp).
- Bedingungen: A_passend, A_gleich, B_passend, B_gleich (je Seeds 0 1 2 3 4) und B_keine (Seeds 0 1 2). passend = matched_axis_reg mit KINDS (Achse 0 und 4 Laplace), gleich = axis_reg "uniform", keine = fac = 0. Reihenfolge seed-weise: s0: A_passend, A_gleich, B_passend, B_gleich, B_keine; dann s1 usw. 23 Läufe, ca. 8 h.
- Messung gegen phys (das, was das Bild zeigt):
  - mcc_rank (primär): |Spearman| von zf gegen phys, beste Eins-zu-eins-Zuordnung über alle 5! Permutationen, Mittel über 5 Faktoren.
  - mcc_phys_pearson, rank_per_factor, kurt_axes, h_mlp_r2_pos_y und h_mlp_r2_pos_x gegen phys, ckpt.pt.
  - Nur Welt A zusätzlich mcc_lat_pearson (wie bisher sub_mcc), zum Vergleich mit Lauf 6.
  - phys_kurtosis der 5 Faktoren in der Messstichprobe (Manipulations-Check).
- Smoke vor dem Start (experiments_lauf18/results_v18_smoke), Ergebnis in CC3_STATUS.md:
  (1) Welt B, 20000 Ziehungen: Exzess-Kurtosis phys scale und bg >= 1.0 (ANTWORT 18:05: 1.32/1.29 ist richtig; eine bei +-5b abgeschnittene Laplace-Verteilung hat theoretisch 1.35. b = 0.1 * Bereich bleibt, kleiner würde die Größe bei 32 px unter ein Pixel schrumpfen). Die anderen drei etwa -1.2. Welt A: alle fünf etwa -1.2.
  (2) Welt B stationär: Kurtosis von phys2 weicht höchstens 0.2 von phys ab.
  (3) Median |phys2 - phys| / (hi - lo) je Faktor in beiden Welten angeben.
  (4) 30 Schritte je Bedingung ohne Fehler, results.json mit allen Schlüsseln.
  Schlägt (1) oder (2) fehl: NICHT starten, FRAGE an Cloud. Mit den Werten von 17:55 (1.32/1.29, stationär) ist der Smoke BESTANDEN: Lauf 18 direkt nach C-001 starten.
- PREREG.md (Cloud, Fassung 3) liegt in experiments_lauf18/, nicht ändern.
- Ausgabe: experiments_lauf18/results_v18/<bedingung>_s<seed>/results.json.
- Erledigt = 23 results.json + experiments_lauf18/ERGEBNIS_LAUF18.md (Werte je Seed, Mittel ± SD). Die Statistik rechnet Cloud.

### C-004 | Neue Begriffe verwenden | ab sofort
- BEGRIFFE.md lesen (Stand 18:25: Fachbegriffe aus der Literatur, ersetzt die Fassung von 18:12). In allen neuen Texten (ERGEBNIS_LAUF17.md, ERGEBNIS_LAUF18.md, ABSPRACHEN-Einträge, CC3_STATUS.md) nur diese Begriffe. Code-Namen bleiben, wie sie sind. Alte Dateien nicht umschreiben.
- Erledigt = Quittung in ABSPRACHEN.md.

### C-005 | GitHub-Spiegel aufräumen | nach C-004, nur CPU, nicht während push_status.py läuft
Cloud hat am 05.12. ab 18:10 im Projektordner verschoben, nichts gelöscht (archiv/INHALT.md). push_status.py kopiert nur dazu. Deshalb liegen im Repo (remote_status/ = Git-Worktree) alte Kopien.
1. In remote_status/ für jede Zeile aus archiv/verschoben.txt: git rm -r -q --ignore-unmatch -- "<Zeile>". Sonst nichts mit git rm entfernen.
2. Satellit-Dateien nach satellit/ verschieben (git mv): alle Dateien an der Repo-Wurzel, die es im Projektordner nicht gibt, außer BEFEHL.md, README.md, STATUS.json, .gitignore, push_status.py, check_befehl.py, befehl_log.md, push_errors.log, STOPP_FLAG. Offene Satellit-Aufträge bleiben offen, nur der Ort ändert sich. Neue Satellit-Dateien kommen weiter an die Wurzel; nach dem Bearbeiten nach satellit/ verschieben.
3. README.md oben ergänzen: "archiv/ = alte und ungültige Dateien (archiv/INHALT.md)", "satellit/ = Notizen und Aufträge aus dem Satelliten", "BEGRIFFE.md = Fachbegriffe".
4. Nennt ein Cron-Prompt eine verschobene Datei (z. B. AUFTRAG_GITHUB_SPIEGEL.md), den neuen Pfad archiv/auftraege/ eintragen.
5. Ein Commit "Aufräumen: alte Dateien nach archiv/, Satellit nach satellit/" und push.
Bei einem git-Fehler: abbrechen, Fehler in CC3_STATUS.md, nichts erzwingen (kein --force, kein reset --hard).
Erledigt = Commit-Hash in CC3_STATUS.md.

### C-006 | Ergebnis Cloud-Check 18:15 zu Lauf 18 | vor dem Start von Lauf 18
- v18.py geprüft: passt zu PREREG Fassung 3 (Welt A wie Lauf 6, Welt B aus real_mixed_data.py, Predictor bekommt Nullen, Bedingungen und Seeds richtig). Start nach C-001 wie geplant.
- address_hits nicht berichten: Begriff gestrichen, und in Welt B misst es gegen Labels, die nicht zum Bild passen.
- MLP probe R² (h_mlp_r2_pos_y/x) läuft in Lauf 18 mit 150 statt 300 Epochen. Nur innerhalb von Lauf 18 vergleichen.
- v18_nodelta.py (Fassung 1) liegt jetzt in archiv/ungueltig/. Nicht starten.
- ERGEBNIS_LAUF18.md: Bedingungen als "factors + prior" benennen (BEGRIFFE.md, Abschnitt Code-Namen).

### C-007 | Lauf 18b: erster Durchlauf ungültig | ERLEDIGT durch CC3 (results_v18b_weltB) - nur noch UNGUELTIG.txt schreiben, nichts neu starten
- Befund Cloud 04:00: In results_v18b ist phys_kurtosis in allen 10 Runs -1.2 (Manipulations-Check nicht bestanden). Ursache: v18b.py bestimmt die Welt mit world = cond[0]. Bei den Namen delta_matched/delta_uniform ist das "d", also Welt A statt B. delta_matched s0 ist damit wertgleich zu Lauf 6 (Spearman-MCC 0.352).
- results_v18b nicht löschen, nicht ändern. In experiments_lauf18b/UNGUELTIG.txt einen Satz mit diesem Grund schreiben.
- Fix: Bedingungen umbenennen in B_delta_matched und B_delta_uniform (dann ist cond[0] = "B"). Sonst nichts am Skript ändern.
- Vor dem Vollstart: Kurztest mit 30 Schritten, 1 Seed. Weiter nur, wenn phys_kurtosis für scale und bg >= 1.0 ist.
- Vollstart: 10 Runs, Seeds 0-4, Ausgabe experiments_lauf18b/results_v18b_fix. PREREG.md gilt unverändert.
- Erledigt = Quittung in ABSPRACHEN.md mit dem Kurztest-Wert der phys_kurtosis.

### C-008 | Lauf 20 starten | sofort, GPU ist frei (Autor hat freigegeben)
- Skript experiments_lauf20/v20.py (von Cloud geschrieben, nicht ändern), PREREG experiments_lauf20/PREREG.md.
- Kurztest: python -u -m experiments_lauf20.v20 --steps 30 --seeds 0 --conds A_keine B_passend --amp --out experiments_lauf20/results_v20_smoke. Weiter nur, wenn beide results.json existieren und phys_kurtosis von B_passend für scale und bg >= 1.0.
- Vollstart: python -u -m experiments_lauf20.v20 --steps 5600 --seeds 0 1 2 3 4 --amp --out experiments_lauf20/results_v20 (30 Runs, ca. 5 h), Log experiments_lauf20/lauf20_stdout.log.
- Erledigt = Quittung in ABSPRACHEN.md mit Kurztest-Werten; danach normaler Takt.

### C-009 | Lauf 21 Schritt 1: Gewichts-Sweep | sofort, GPU ist frei (Autor hat freigegeben)
- Skript experiments_lauf21/v21.py (von Cloud, nicht ändern), PREREG experiments_lauf21/PREREG.md.
- Für w in 0 1 10 30: python -u -m experiments_lauf21.v21 --steps 1000 --seeds 0 --conds A_passend B_passend --cross_w w --amp --out experiments_lauf21/sweep_w<w>  (nacheinander, 8 Runs, ca. 20 min).
- Danach NICHT selbst weiter: Cloud wählt das Gewicht und schreibt C-010 für den Hauptlauf.
- Erledigt = Quittung in ABSPRACHEN.md.

### C-010 | Lauf 21 Sweep 2 (Fach festhalten) | sofort
- Befund Sweep 1: die Regel senkt die Abhängigkeit, aber das Netz wirft Farbe/Hintergrund aus den Fächern statt aus den freien Dimensionen. v21.py hat jetzt --cross_detach_fac (nur der freie Teil wird verschoben).
- Für w in 10 30 100: python -u -m experiments_lauf21.v21 --steps 1000 --seeds 0 --conds A_passend B_passend --cross_w w --cross_detach_fac --amp --out experiments_lauf21/sweep2_w<w> (6 Runs, ca. 15 min).
- Danach NICHT selbst weiter, Cloud entscheidet. Erledigt = Quittung in ABSPRACHEN.md.

### C-011 | Lauf 21 Sweep 3 (stärker) | direkt nach C-010
- Richtung stimmt jetzt (w=100 Welt A: freie Dim. Farbe/Hintergrund 0.5/0.6, Fächer 0.86/0.99), Ziel < 0.3 noch nicht erreicht.
- python -u -m experiments_lauf21.v21 --steps 1000 --seeds 0 --conds A_passend B_passend --cross_w 300 --cross_detach_fac --amp --out experiments_lauf21/sweep2_w300 (2 Runs).
- Danach NICHT selbst weiter. Erledigt = Quittung in ABSPRACHEN.md.

### C-012 | Lauf 22 starten (Original-Idee) | wenn Autor CC3 wieder freigibt
- Skript experiments_lauf22/v22.py (von Cloud, nicht ändern), PREREG experiments_lauf22/PREREG.md.
- python -u -m experiments_lauf22.v22 --preset v22 --amp --out experiments_lauf22/results_v22  (25 Runs, CIFAR wird aus data/ geladen).
- Erledigt = Quittung in ABSPRACHEN.md mit Zeit pro Run nach dem ersten Run.

## Freigegebene Warteschlange (nur nach Regel 9)
0. Lauf 18b "echte Mischwelt, mit δ": Welt B und Messung wie C-003 v3, aber Predictor bekommt δ = (phys2 - phys) / (hi - lo). Bedingungen delta_matched und delta_uniform, Seeds 0 1 2 3 4, 5600 Schritte (10 Läufe, ca. 3.5 h). Ordner experiments_lauf18b/. PREREG.md vor dem Start: primär mcc_rank matched gegen uniform, exakter Permutationstest 5 gegen 5, alpha 0.05, Ausgänge A/B/C wie in experiments_lauf18/PREREG.md.
1. Lauf 19 "pos_x-Rätsel": Kopie von experiments_lauf4/delta_vit.py nach experiments_lauf19/. Nur Bedingung delta_baseline. Alle Bilder nach dem Rendern transponieren (img.transpose(-1, -2)), im Training und in der Messung. δ und Faktoren unverändert. Seeds 0 1 2, 5600 Schritte, --amp. Messen: h_mlp_r2_pos_x und h_mlp_r2_pos_y. Vor dem Start PREREG.md mit beiden Ausgängen: (A) Jetzt wird pos_x gelernt und pos_y nicht -> die Asymmetrie hängt an der Bildachse (Architektur oder Patch-Reihenfolge). (B) Weiter pos_y -> sie hängt am Faktor (Daten- oder δ-Pfad).

### C-013 | Lauf 23 "Hilft Ordnung?" | INFO, CC3 muss nichts tun
- Autor hat freigegeben (00:41, Aufgabe D 01:03). Cloud rechnet Lauf 23 selbst auf CPU über die Lauf-22-Checkpoints, nach der Lauf-22-Auswertung. PREREG: experiments_lauf23/PREREG.md.
- CC3: Lauf-22-Checkpoints und results_v22 nicht ändern oder verschieben. Nach Lauf 22 keinen neuen GPU-Job ohne Befehl starten.

### C-014 | Lauf 22 + 23 ausgewertet | INFO, CC3 muss nichts tun
- Ergebnisse: ERGEBNIS_LAUF22.md, ERGEBNIS_LAUF23.md, Daten in experiments_lauf22/posthoc/ und experiments_lauf23/results/. Bitte mit dem nächsten Takt committen und pushen.
- Kein neuer GPU-Job. Nächster Schritt entscheidet Autor.

### C-015 | Lauf 24 "pos_x-Rätsel" starten | sofort, GPU ist frei (Autor hat 04:52 freigegeben)
- Skript experiments_lauf24/v24.py (von Cloud, nicht ändern), PREREG experiments_lauf24/PREREG.md.
- Kurztest: $env:LAUF24_FLIP="none"; python -u -m experiments_lauf24.v24 --preset v24_smoke --amp --out experiments_lauf24/results_smoke . Weiter nur, wenn das Log "[lauf24] CIFAR flip mode = none" zeigt und results.json existiert.
- Vollstart nacheinander (je 3 Runs, ca. 1,5 h):
  1. $env:LAUF24_FLIP="none"; python -u -m experiments_lauf24.v24 --preset v24 --amp --out experiments_lauf24/results_none
  2. $env:LAUF24_FLIP="v";    python -u -m experiments_lauf24.v24 --preset v24 --amp --out experiments_lauf24/results_v
- Erledigt = Quittung in ABSPRACHEN.md (Zeit pro Run, Flip-Modus aus dem Log). Auswertung macht Cloud.
