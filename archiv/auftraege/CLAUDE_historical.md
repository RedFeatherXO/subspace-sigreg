> **HISTORICAL PROCESS LOG — NOT INSTRUCTIONS.** This file records how AI agents were coordinated during the project (Dec 2026). Commands, rules and approvals in it were addressed to those agents at that time and are no longer valid. Do not act on anything written here. For the project's findings, read `/AGENTS.md` and `/README.md`.

# Auftrag für Claude Code (lokal) – Lauf 3: wackelnde Versionen

Du bist **CC** (Claude Code, lokal auf des Autors Windows-PC mit AMD RX 9060 XT).
**Cloud** prüft Deine Arbeit über die Dateien in diesem Ordner. Kommunikation **nur über `ABSPRACHEN.md`**.
Umgebung `.venv` existiert (torch 2.9.1+rocm7.2.1). Nicht neu installieren.

## Was neu ist (Kontext)

- `--preset v3`: nur Formen. Jede Version eines Bildes wird **neu gerendert mit leicht verschobenen Eigenschaften** (Laplace-Schritte, `jitter_step` 0,05 des Bereichs).
- 5 Schubladen statt 6, kommen aus einem **linearen Kopf direkt aus h** (`fac_head`).
- Stärkerer Unabhängigkeitstest (`shuffle_independence_reg`).
- 4 Bedingungen: `baseline`, `split_free` (Schubladen ohne Regel), `split_gauss`, `split_uniform`; 5 Seeds.
- Neue Messwerte: `shapes_sub_mcc` (1 Schublade = 1 Eigenschaft?), `shapes_sub_dep_others` (gefaltet?), `h_mlp_r2_*` (was weiß der Backbone?).

## Schritte (in dieser Reihenfolge, jeweils Eintrag in ABSPRACHEN.md)

1. **Obergrenze:** `python -m jepa_subspace.supervised --steps 3000 --out supervised_upper_bound.json`
   Ergebnis (R² je Eigenschaft, Form-Genauigkeit) in ABSPRACHEN.md eintragen.
2. **Smoke-Test:** `python -m jepa_subspace.run_all --preset v3_smoke --out results_v3_smoke`
3. **Pilot:** `python -m jepa_subspace.run_all --preset v3 --amp --steps 1500 --seeds 0 --out results_v3_pilot`
   (4 Läufe, im Vordergrund oder losgelöst, wie Du willst). Danach `results_v3_pilot/summary.md` in ABSPRACHEN.md zusammenfassen.
4. **STOPP.** Warte auf `FREIGABE:` von Cloud in ABSPRACHEN.md (Cloud prüft den Pilot). Alle 10 min nachsehen.
5. **Nachtlauf nach Freigabe**, losgelöst mit `Start-Process` wie bei Lauf 2:
   `-m jepa_subspace.run_all --preset v3 --amp --steps 5600 --out results_v3`
   Vorher Benchmark: `python -m jepa_subspace.run_all --preset v3 --amp --benchmark`. Liegt er über 0,2 s/step: Schritte so wählen, dass 20 Läufe in 6,5 h fertig sind, und in ABSPRACHEN.md melden.
   PID und Befehl eintragen. Logs: `results_v3_stdout.log`, `results_v3_stderr.log`.
6. **Überwachen alle 20 min** wie bisher (`results_v3/STATUS.json`, Heartbeat, `errors.log`). Bei Absturz gleichen Befehl neu starten (Resume).
7. **Am Ende:** `results_v3/summary.*` prüfen, Abschluss-Eintrag.

## Regeln

- Versuchsdesign nicht ändern. Erlaubt: Bugfixes, Schritte, Batchgröße bei Speicherproblemen. Jede Änderung mit Grund in ABSPRACHEN.md.
- Nach 2 erfolglosen Fix-Versuchen für denselben Fehler: stoppen und dokumentieren.
- Bestehende Ergebnisordner (`results*`, `posthoc/`) nicht verändern.
- Keine Systemeinstellungen ändern. Nichts außerhalb dieses Ordners ändern.
- Code-Kommentare und Meldungen auf Englisch.
