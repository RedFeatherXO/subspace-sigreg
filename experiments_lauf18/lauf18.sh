#!/bin/bash
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m experiments_lauf18.v18 --steps 5600 --seeds 0 1 2 3 4 --conds A_passend A_gleich B_passend B_gleich B_keine --amp --out experiments_lauf18/results_v18
echo "V18 DONE"
