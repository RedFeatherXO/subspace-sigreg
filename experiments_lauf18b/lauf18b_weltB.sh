#!/bin/bash
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m experiments_lauf18b.v18b --steps 5600 --seeds 0 1 2 3 4 --conds delta_matched delta_uniform --amp --out experiments_lauf18b/results_v18b_weltB
echo "V18B-WELTB DONE"
