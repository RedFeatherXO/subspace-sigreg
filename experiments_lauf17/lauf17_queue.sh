#!/bin/bash
cd <PROJECT_ROOT>
# RANGREGEL: beauftragter Lauf 17 (Formbare Position) NACH lauf16-Pilot
while kill -0 2031 2>/dev/null; do sleep 60; done
echo "== lauf16 done, starte lauf17 formbar_matched 3 seeds 20000 =="
.venv/Scripts/python.exe -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 0 1 2 --conds formbar_matched --amp --out experiments_lauf17/results_v17_formbar
echo "== kontrollarme =="
.venv/Scripts/python.exe -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 0 1 2 --conds formbar_uniform formbar_only --amp --out experiments_lauf17/results_v17_formbar
echo "V17 QUEUE DONE"
# Nachtrag: matched s1/s2 nachholen (KeyError-Fix)
.venv/Scripts/python.exe -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 1 2 --conds formbar_matched --amp --out experiments_lauf17/results_v17_formbar
echo "V17 MATCHED-NACHTRAG DONE"
