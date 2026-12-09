#!/bin/bash
cd <PROJECT_ROOT>
for w in 0 1 10 30; do
  .venv/Scripts/python.exe -u -m experiments_lauf21.v21 --steps 1000 --seeds 0 --conds A_passend B_passend --cross_w $w --amp --out experiments_lauf21/sweep_w$w
done
echo "V21 SWEEP DONE"
