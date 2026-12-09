#!/bin/bash
cd <PROJECT_ROOT>
for w in 10 30 100; do
  .venv/Scripts/python.exe -u -m experiments_lauf21.v21 --steps 1000 --seeds 0 --conds A_passend B_passend --cross_w $w --cross_detach_fac --amp --out experiments_lauf21/sweep2_w$w
done
echo "V21 SWEEP2 DONE"
