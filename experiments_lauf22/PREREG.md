# PREREG Lauf 22: Zurück zur Original-Idee (Cloud, 06.12. 13:40, vom Autor freigegeben)

Idee (02_Herkunft_der_Idee.md): Unterräume im latenten Raum mit eigener Verteilung -> Spezialitäten; Regel nur für einen Datentyp.
Design: Code von Lauf 1 (jepa_subspace), CIFAR + Shapes in jedem Batch, z = 256 = 240 isotrop (SIGReg, alle Daten) + 16-dim Unterraum. Regel des Unterraums nur auf Shapes-Bildern; CIFAR-Zeilen im Unterraum auf Mittel 0 / Streuung 1 festgelegt (kein Kollaps). 5600 Schritte, 5 Seeds.
Arme: baseline (LeJEPA), split_free (Unterraum ohne Regel), split_uniform (faktorisiert), split_laplace (schwerschwänzig), split_uniform_all (Regel auf allen Daten: prüft, ob die Aufteilung nach Datentyp zählt).
Unabhängige Prüfung eingearbeitet: Hungarian-MCC, Unterraum 16 statt 64, Kontrollarm _all, Kollaps-Schutz.
Messung im Lauf: CIFAR-Probe (h, z), shapes_sub_mcc/R2/DCI/MIG, Kurtosis. Nach dem Lauf (Cloud, aus ckpt): Faktoren aus Unterraum vs Rest (linear + MLP), Läsionstest (Unterraum vs zufälliger 16-dim Ausschnitt des Rests abschalten: Delta Shapes-R2 und Delta CIFAR-Probe), Spezialisierungsindex.
Kriterien (gepaart nach Seed):
- P1 Regel greift: Kurtosis uniform etwa -1.2, laplace etwa +3.
- P2 Spezialität: split_uniform Unterraum-MCC > baseline-Ausschnitt und > split_free in 5/5 Seeds.
- P3 Allrounder bleibt: CIFAR-Probe auf h fällt höchstens 3 Punkte unter baseline.
- P4 Areal: Spezialisierungsindex > 1 und über split_uniform_all und baseline.
- Ein Varianz-Verhältnis allein zählt nicht.
"Sparse" ist hier nur schwerschwänzig (Laplace), kein echtes Sparse Coding (ReLU/L1); ein echter Sparse-Arm wäre ein späterer Lauf.

## Nachtrag Cloud 07.12. 02:15: genaue Definition P4 (nach Trainingsende, VOR jeder Läsions-Rechnung)
- Daten: 8000 Shapes (6000 Training/2000 Test, Seed 1234), CIFAR 10000 Training/5000 Test. Unterraum = die letzten 16 Dim. von z (bei baseline nur ein Vergleichsausschnitt).
- Leser auf intaktem z trainiert: Ridge (5 Faktoren) und MLP für Shapes, linearer Klassifikator für CIFAR.
- Läsion nur im Test: Dimensionen auf ihren Trainings-Mittelwert (je Datentyp) setzen.
- dS = Shapes-R² intakt - lädiert (Mittel 5 Faktoren; Ridge primär, MLP sekundär). dC = CIFAR-Genauigkeit intakt - lädiert.
- Referenz: 20 zufällige 16er-Ausschnitte aus den übrigen 240 Dim., Mittelwert.
- SI_S = dS_sub/dS_rand, SI_C = dC_sub/dC_rand (Nenner mindestens 1e-3). SI = SI_S/SI_C.
- P4 erfüllt: SI > 1 UND SI_S > 1 in split_uniform, und log(SI) split_uniform > split_uniform_all sowie > baseline, gepaart nach Seed, exakter Vorzeichen-Permutationstest (32 Permutationen, einseitig, alpha 0.05).
