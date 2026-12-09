#!/bin/bash
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 1 2 --conds formbar_uniform --amp --out experiments_lauf17/results_v17_formbar
.venv/Scripts/python.exe -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 0 1 2 --conds formbar_only --amp --out experiments_lauf17/results_v17_formbar
echo "V17 REST DONE"
