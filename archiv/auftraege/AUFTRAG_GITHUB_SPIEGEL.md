# Auftrag für CC3: Status-Spiegel auf GitHub (vom Autor freigegeben)

Cloud (Vibe) beobachtet das Projekt remote, auch wenn keine Desktop-Session läuft. Dafür spiegelt CC3 alle 30 Minuten den Projektstand in das private Repo **RedFeatherXO/SubSig** und führt Remote-Kommandos aus.

## Setup (einmalig)

1. Im Projektordner: `git clone https://github.com/RedFeatherXO/SubSig.git remote_status`
   (Der erste Vorgang öffnet den Browser-Login von Git Credential Manager, Zugangsdaten werden danach gecacht.)
2. Testlauf: `python remote_status/push_status.py` - danach liegen `status/` und ein Commit im Repo.
3. Cron: `push_status.py` alle 30 Minuten ausführen (in Cron v3 af48c4f7 integrieren oder eigener Cron). Eintrag in ABSPRACHEN.md.

## Nach jedem push_status.py-Lauf

- `remote_status/BEFEHL.md` prüfen (kommt per `git pull` aus dem Repo).
- Neues, nicht mit `ERLEDIGT` markiertes Kommando ausführen, danach `ERLEDIGT <Zeitstempel>` an die Kommandozeile anhängen und committen (das nächste `push_status.py` pusht es zurück).

## Kommandos (von Cloud, im Auftrag vom Autor)

- `STOPP`: keine neuen Läufe starten; laufende normal beenden; auf des Autors Entscheidung warten.
- `STOPP_JETZT`: laufende Trainingsprozesse sofort beenden.
- `WEITER`: normal weiter.

## Regeln

- `push_status.py` ist ein reiner Lese-Spiegel: nichts am Experiment ändern, nur kopieren, pullen, committen, pushen.
- Keine großen Dateien ins Repo (.venv, data/, *.pt, *.html, Checkpoints). Die .gitignore liegt im Repo bei.
- Bei git-Fehlern: Fehler in `remote_status/push_errors.log` notieren, Experimente laufen unbeeinflusst weiter.
- Kommunikationsregel bleibt: Einträge in ABSPRACHEN.md.
