# PREREG Lauf 17 "Formbare Position" (Autor KORREKTUR_LAUF16_FORMBARE_POSITION.md, DRINGEND, 13:12)

## Welt-Variante (präzise Ziehung, dokumentiert)
pos_y (mixed latent idx 2, Range [-0.45, 0.45]): Laplace um 0 mit b=0.12 (spitz, mitten-lastig) + 5% der Ziehungen uniform ueber volle Range (Rand-/Randnahe-Positionen bleiben mit kleiner Wahrscheinlichkeit erhalten — Patch-Uebergaenge im Test). Alle anderen Faktoren unveraendigt (KINDS: scale laplace, pos_x uniform, hue uniform, bg laplace).

## Conds (3 Seeds 0-2, 20.000 steps, 32px AMP, lam=0.05)
- formbar_matched: matched-Regel inkl. NEUER pos-Form (laplace auf pos_y-Achse, KINDS_NEW=[laplace, uniform, laplace, uniform, laplace])
- formbar_uniform: pos-Achse mit uniform-Regel (alte KINDS) — Form-Verstoss-Kontrolle
- formbar_only: delta_only (keine Verteilungsregel) — Kontrollarm

## Messung (ERGAENZUNG 2 zwingend)
- kurt der pos-Schublade (nimmt sie die Zielform an?)
- sub_mcc JE ACHSE (ist wirklich pos_y drin? Konfund "spitz aber falscher Inhalt")
- Manipulations-Check: z pos-Achse drehen -> gezielte pos-Aenderung (hier: lin_r2/corr der pos-Achse mit pos_y nach Training = Zuordnung; plus h_posy/z_posy)
- Ausgang 1 (pos wandert ein) NUR bei Form + Zuordnung + Manipulation zusammen; "spitz aber kein pos" separat ausweisen.

## Ausgaenge (neutral)
- pos wandert ein -> Grenze war nur Formbarkeit der Ziehung.
- pos bleibt draussen trotz passender Form -> Grenze in Kodierung+Kopf; Spektral-Regel wird notwendig.

devil4: delta-Definition mit neuer Ziehung bleibt sauber (GT-Diffs ueber phys), Welt-Statistik dokumentiert (hier: b=0.12, 5% uniform-Rand).
