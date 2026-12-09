# Auftrag für Claude Code (lokal, zweite Instanz) – Spielzeug-Welt 2: gemischte Verteilungen

Du bist **CC2**. Eine andere Instanz (**CC**) führt gleichzeitig Lauf 3 auf der GPU aus.
**Die `CLAUDE.md` in diesem Ordner gehört CC und gilt nicht für Dich.** Ändere sie nicht und starte nichts davon.
Kommunikation mit Cloud (und CC) **nur über `ABSPRACHEN.md`**, Einträge mit `CC2:` beginnen, unter einer eigenen Überschrift `## Spielzeug-Welt 2`.
Umgebung: `.venv` existiert schon (torch). Nicht neu installieren.

## Frage

Bisher waren alle echten Eigenschaften gleichverteilt. Was passiert in einer Welt mit **gemischten** Verteilungen?
1. Hilft eine **passende Zielform pro Achse** (3 gleichverteilt + 2 Laplace)?
2. Sortiert die Zielform die Eigenschaften von selbst in die passenden Achsen („Zielform als Adresse“)?
3. Kann das Modell die Form **selbst lernen**, wenn man nur „bloß nicht Gauss“ verlangt (wie FastICA)?

## Umsetzung

Neue Datei `jepa_subspace/toy2.py`. Wiederverwenden aus `jepa_subspace/toy.py`: `Mixer` (mit `strength=1.5`), `mcc`, `lin_r2`, `dep_from_others`, `reflect`, `laplace`. Aus `jepa_subspace/losses.py`: `sigreg`, `epps_pulley`, `independence_reg`, `shuffle_independence_reg`. **`toy.py` und alle anderen Dateien nicht ändern.**

**Welt (5 Eigenschaften, alle Varianz 1, unabhängig):**
- s1–s3 gleichverteilt auf [−√3, √3]
- s4–s5 Laplace mit b = 1/√2
- Wackelnde Paare **stationär** über den Umweg Gleichverteilung: u = F(s) (Verteilungsfunktion der jeweiligen Eigenschaft), u' = reflect(u + Laplace-Schritt, 0, 1), s' = F⁻¹(u'). Schrittgröße in u: 0,04. So bleibt jede Verteilung über die Zeit gleich.
- Beobachtung x = Mixer(s) + 0,02 · Rauschen.

**Encoder und Training** wie in `toy.py`: MLP 20 → 128 → 128 → 5, Adam lr 1e-3, Gradient-Clipping 1,0, 2500 Schritte, Batch 512, Loss = 0,95 · Vorhersage + 0,05 · Regel (Regel jeweils über beide Versionen gemittelt).

**Bedingungen:**
1. `all_gauss`: SIGReg auf alle 5 Achsen (128 Richtungen)
2. `all_uniform`: Achsentest gleichverteilt auf alle 5 Achsen + `independence_reg` + `shuffle_independence_reg`
3. `matched`: Achsentest pro Achse mit Ziel-Liste **[uniform, uniform, uniform, laplace, laplace]** + beide Unabhängigkeitstests. Dafür eine kleine Funktion schreiben, die `epps_pulley` je Spalte mit eigener Zielverteilung aufruft.
4. `learned_nongauss`: keine feste Form. Regel = Mittelwert² + (Varianz − 1)² je Achse + beide Unabhängigkeitstests − γ · Σ Negentropie. Negentropie je Achse (FastICA-Näherung, auf standardisierter Achse y): J(y) = (Mittelwert von log cosh(y) − 0,3746)². Den Wert γ vorher an Seed 0 mit 1, 10 und 100 ausprobieren, den mit dem höchsten MCC nehmen, Wahl und Begründung in `ABSPRACHEN.md` notieren.

**Messwerte je Lauf:**
- `lin_r2`, `mcc`, `dep_others` wie in `toy.py`
- `address_hits`: Bei der besten Zuordnung Achse ↔ Eigenschaft (aus der MCC-Permutation): Anteil der beiden Laplace-Eigenschaften (s4, s5), die auf einer der Achsen 4–5 landen. Zufall wäre 0,4. Für alle Bedingungen ausrechnen (bei `all_*` und `learned` als Vergleich).
- Kurtosis je Achse (zum Vergleich: gleichverteilt −1,2, Laplace +3)

**Läufe:** 4 Bedingungen × 5 Seeds. **Nur auf CPU** (`device = cpu`, `torch.set_num_threads(4)`), damit Lauf 3 die GPU für sich hat. Erwartete Dauer: ca. 20–40 min.

## Prüfen, bevor Du startest

- Kurzer Test mit 1 Seed und 300 Schritten pro Bedingung: läuft ohne Fehler, keine NaN.
- Prüfe einmal mit 100.000 Stichproben, dass die wackelnden Paare stationär sind: Varianz und Kurtosis von s und s' je Eigenschaft gleich (±5 %).

## Ergebnis

- `toy2_results.json`: alle Läufe einzeln.
- `ERGEBNIS_SPIELZEUGWELT2.md`, **kurz**: Kernaussage zuerst (2–3 Sätze), dann eine Tabelle (Mittelwert ± Std über 5 Seeds: lin. R², MCC, address_hits, mittlere Kurtosis der Achsen 1–3 und 4–5), dann 3–5 Sätze Einordnung und Grenzen. Einfache Sprache, Autor soll es ohne Fachwissen verstehen.
- Abschluss-Eintrag in `ABSPRACHEN.md`.

## Regeln

- Nur neue Dateien anlegen: `jepa_subspace/toy2.py`, `toy2_results.json`, `ERGEBNIS_SPIELZEUGWELT2.md`. Bestehende Dateien nicht ändern (außer Einträge in `ABSPRACHEN.md` anhängen).
- Keine GPU benutzen. Nichts außerhalb dieses Ordners ändern. Keine Systemeinstellungen ändern.
- Code-Kommentare und Meldungen auf Englisch.
- Wenn etwas unklar ist oder 2 Fix-Versuche scheitern: in `ABSPRACHEN.md` mit `FRAGE:` melden und warten.
