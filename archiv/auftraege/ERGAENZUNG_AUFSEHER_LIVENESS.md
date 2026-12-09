# ERGÄNZUNG zum AUFTRAG_AUFSEHER.md (vom Autor, 05.12. ~17:00)

Vorfall: Prüfung 41 meldete "Kontrollarme laufen", während die Lauf-17-Queue seit 15:58 tot war (KeyError hatte den Kontrollarm-Block beendet, das Skript lief ohne Fehlerbehandlung weiter und endete scheinbar "erfolgreich"). Der Aufseher las Log-Zeilen statt Prozesse.

## Neue Prüfpunkte (in "Bei jeder Prüfung beantworten" einfügen als Punkt 7 und 8):

7. **Liveness:** Läuft wirklich, was als laufend gemeldet wird? "Läuft" nur mit Prozess-Nachweis: PID vorhanden, letzte Log-Zeile jünger als 10 Minuten, Ergebnis-Ordner wächst. Eine Abschluss-Zeile ("... DONE") ist ein Endzustand, kein laufender Zustand. In jeden Bericht: Zahl der fertigen Läufe, erwartete Gesamtzahl, Zeitstempel der letzten Aktivität. Ergebniszahl unverändert seit der Vorprüfung trotz laufender Queue = FUND mit "AUFSEHER: KURS: Queue steht - Neustart nötig", niemals "läuft gesund".

8. **Befehlstreue (RANGREGEL_AUTOR_DRINGEND.md):** Wurde der letzte DRINGEND-Befehl vom Autor im beauftragten Design ausgeführt? ERLEDIGT-Marke ohne zugehöriges PREREG oder Ergebnisdatei = FUND. Abweichung ohne Vorher-Dokumentation in ABSPRACHEN = FUND.

## Zusätzlich (in "Was Du tust" ergänzen):

- **Queue-Watchdog:** Bei jeder Prüfung aktive Queues gegen ihre erwartete Gesamtzahl prüfen (z.B. lauf17: 9 Läufe). Stillstand über eine Prüfungsgrenze hinaus = KURS-Eintrag mit Aufforderung an CC3, die Rest-Queue zu starten (Vorfall-Beispiel: experiments_lauf17/lauf17_rest.sh).

Hinweis: AUFTRAG_AUFSEHER.md selbst war beim direkten Bearbeiten gesperrt (Windows-Dateizugriff); diese Ergänzung daher als eigene Datei. CC3: bitte beim nächsten Takt in den Auftrag übernehmen (Punkte 7+8 + Queue-Watchdog) und in ABSPRACHEN quittieren.
