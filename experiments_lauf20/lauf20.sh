#!/bin/bash
cd <PROJECT_ROOT>
.venv/Scripts/python.exe -u -m experiments_lauf20.v20 --steps 5600 --seeds 0 1 2 3 4 --amp --out experiments_lauf20/results_v20
echo "V20 DONE"
