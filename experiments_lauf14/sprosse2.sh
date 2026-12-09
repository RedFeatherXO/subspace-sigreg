#!/bin/bash
# Sprosse 2 (Wasch-Effekt-Test, IDEE_AUTOR_SKALIERUNGSPROTTE2): NUR nach Queue-Bloecken (all_laplace/gauss/delta_only) starten.
cd <PROJECT_ROOT>
if [ -f remote_status/STOPP_FLAG ]; then echo "STOPP_FLAG aktiv - nicht starten"; exit 1; fi
.venv/Scripts/python.exe -u -m jepa_subspace.run_all --preset scale --steps 40000 --ckpt-every 10000 --amp \
  --conditions baseline split_uniform --seeds 0 1 \
  --out experiments_lauf14/results_sprosse2 > experiments_lauf14/sprosse2_stdout.log 2> experiments_lauf14/sprosse2_stderr.log &
echo "SPROSSE2 PID $!"
