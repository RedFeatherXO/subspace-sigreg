# PREREG Lauf 16 (ideenmotor [NEXT] lauf16_mixed_matched_long, 13:10)

## Frage
Hält der matched-Regel-Vorsprung auf mixed Shapes (Thesen-Kernbedingung) auch bei längerem Lauf? Sprosse 2 zeigte auf uniform 40k: Vorsprung hält (2.6x). Lauf 6/14 waren 5600 steps (mcc 0.336).

## Design
mixed_vit delta_matched, 2 Seeds x 5600 steps, 32px AMP, lam=0.05. out experiments_lauf16/results_v16_pilot/

## Kriterien
- sub_mcc >= 0.336 ueber 2 Seeds (Lauf-6-Niveau halten oder schlagen), h_posy, dep, kurt.
- Positiv -> 40k-Nacht als nächster GPU-Block (nach lauf16); negativ -> dokumentieren.
