#!/bin/bash
# Launch for the 20:00 scaling cron (28d1659b). Run from the project root.
cd <PROJECT_ROOT>
if [ -f remote_status/STOPP_FLAG ]; then echo "STOPP_FLAG aktiv - nicht starten"; exit 1; fi
mkdir -p experiments_scale
.venv/Scripts/python.exe -u -m jepa_subspace.run_all --preset scale --amp \
  --conditions baseline split_uniform --seeds 0 1 \
  --out experiments_scale/results_scale > experiments_scale/scale_stdout.log 2> experiments_scale/scale_stderr.log &
echo "scale PID $!"
