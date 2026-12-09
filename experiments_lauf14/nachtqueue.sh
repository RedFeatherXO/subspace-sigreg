#!/bin/bash
cd <PROJECT_ROOT>
P=.venv/Scripts/python.exe
echo "== Block1a all_laplace 5 seeds 5600 =="
$P -u -m experiments_lauf6.mixed_vit --preset v3 --steps 5600 --seeds 0 1 2 3 4 --conds delta_all_laplace --amp --out experiments_lauf14/results_v14_alllaplace
echo "== Block1b gauss seeds 2-4 =="
$P -u -m experiments_lauf6.mixed_vit --preset v3 --steps 5600 --seeds 2 3 4 --conds delta_gauss --amp --out experiments_lauf14/results_v14_gauss
echo "== Block2 kontrollarm delta_only 2 seeds 4000 =="
$P -u -m experiments_lauf6.mixed_vit --preset v3 --steps 4000 --seeds 0 1 --conds delta_only --amp --out experiments_lauf14/results_v14_control
echo "QUEUE DONE"
