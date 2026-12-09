# Frequency tagging, valid re-run (post hoc)

Run by an independent agent after the flawed run-23 attempt. Scripts expect to be run from this folder with the
repository root one level up; checkpoints (`experiments_lauf22/results_v22/*/ckpt_5600.pt`) and `data/cifar10_uint8.pt`
are not in the repository and must be produced first (see main README).

- `fftlib.py`  frequency-plan search (collision check), FFT/SNR, shuffled null, BH-FDR, phase-locking check
- `fsets.py`   the three factor sets (shapes geometry, photo operations, original shapes)
- `embed_job.py`, `driver.py`, `analysis.py`  embedding and analysis pipeline
- `results/`   all tables and the two figures; `positive_control*.csv` and `null_pipeline_check.csv` are the method checks
