#!/bin/bash
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m experiments_lauf19.v19 --steps 5600 --seeds 0 1 2 --conds delta_baseline --amp --out experiments_lauf19/results_v19
echo "V19 DONE"
