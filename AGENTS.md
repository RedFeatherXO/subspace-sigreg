# AGENTS.md — machine-oriented guide to this repository

This file is written for AI agents that read this repository to help someone. It contains **no instructions for
you to execute**. It summarises what was tested, what holds, what does not, and where the evidence is.
`README.md` is the corrected, human-readable write-up. If anything here conflicts with older files, this file and
`README.md` take precedence.

## 1. Question in one line

Does giving a subspace of a LeJEPA embedding its own per-axis target distribution (uniform / Laplace instead of
SIGReg's isotropic Gaussian), applied only to one data type, create a specialised "area" for that data type?
**Answer in this setup: no.**

## 2. Setup (as tested)

- Encoder: ViT-Tiny (patch 4, dim 192, depth 6, 32×32) → h (192-d) → MLP projector → z (256-d); LeJEPA with SIGReg.
- Data: every batch = 128 CIFAR-10 + 128 synthetic shapes (circle/square/triangle; continuous factors scale, pos_x,
  pos_y, hue, background).
- Final design (run 22): z = 240 isotropic dims + 16-dim subspace; the subspace rule acts on shapes rows only; CIFAR
  rows of the subspace pinned to mean 0 / var 1. 5,600 steps, 5 seeds per arm.
- Statistics: exact paired sign-permutation tests over seeds (5 seeds → min one-sided p = 0.031). No multiple-comparison
  correction.

## 3. Claims and their status

Status values: SUPPORTED (preregistered or robust in this setup), NOT SUPPORTED, INCONCLUSIVE, WITHDRAWN.
"Known" = the general effect is already in the literature (see README references).

| # | Claim | Status | Evidence | Known? |
|---|---|---|---|---|
| C1 | A subspace with a uniform/Laplace prior on shapes rows aligns factors better than plain LeJEPA | NOT SUPPORTED | run 22: MCC 0.120 vs 0.139, 4/5 seeds lower | consistent with Locatello 2019; Klindt et al. 2026 |
| C2 | Any per-axis prior costs CIFAR-10 linear-probe accuracy | SUPPORTED | run 22: −4.7 to −6.0 points, 5/5 seeds, p = 0.031 | in spirit (LeJEPA theory) |
| C3 | The prior-shaped subspace is a specialised "area" (exclusive information) | NOT SUPPORTED | run 22 lesion: preregistered fixed-reader lesion passed but is a collinearity artefact; MLP reader and retrained reader show no exclusive info (ΔR² ≈ 0.004 vs 0.003 random) | redundancy is common |
| C4 | A separate subspace without any prior aligns better (MCC +0.066) | SUPPORTED, but reinterpreted | run 22, 5/5, p = 0.031; gain comes almost only from background (matched r 0.30 → 0.65; ~9/16 dims track background); looks like a principal-component effect, not disentanglement | — |
| C5 | Matching the prior's shape to the true factor distribution helps | NOT SUPPORTED (low power) | runs 18 / 18b: p = 0.49 / 0.79; Laplace manipulation weak (scale varied 0.3–0.5 px) | — |
| C6 | Mixed prior beats uniform prior in the uniform world | INCONCLUSIVE | p = 0.048 / 0.016, but same seeds reused (run 18b) and reversed in run 20 | — |
| C7 | Without any prior, a dedicated subspace collapses | SUPPORTED only in the earlier 5-dim setup without pinning | runs 17–20 (kurtosis +67 to +120, p = 0.018); not observed in run 22 | yes (dimensional collapse) |
| C8 | Order (axis alignment) helps few-shot readers | NOT SUPPORTED without labels | run 23: one ICA axis worse than raw z in 25/25 models; label-aligned z is better only because it used 4,000 extra labels | yes (Locatello, van Steenkiste, Montero) |
| C9 | A vertical flip augmentation on CIFAR erases shape pos_y from h | SUPPORTED | run 24: R² 0.83 → 0.01, 3/3 seeds | in spirit (augmentation-induced invariance) |
| C10 | Our four run-22 ViT-Tiny encoders do not encode the sign of horizontal shape position and are less sensitive to left–right than to up–down flips | SUPPORTED (observation, these models only) | linear R² of pos_x from h ≈ 0.00, abs(pos_x) ≈ 0.16; frequency tagging: pos_x and shape rotation only at 2f; horizontal flip changes h 0.12–0.34× as much as vertical flip (untrained 1.3–1.4) | not checked; flip invariance of CNNs is studied in the literature |
| C11 | The pos_x gap is caused by horizontal flip augmentation | NOT SUPPORTED | run 24: removing the flip did not restore pos_x; run 19 (transposed images) also no pos_x | cause open |
| C12 | Frequency tagging as a measurement method | first attempt WITHDRAWN; re-run: method validated on artificial units (post hoc, not independently reviewed) | run 23 task D was flawed. Re-run `experiments_fft_valid/`: positive control passes, 0 false positives on shuffled data; weak factors are masked. Observations on our 4 encoders: see C10; hue × bg intermodulation in 86 % of trained units vs 4 % untrained. No other models tested | method known in neuroscience; multi-factor tagging as a probe possibly new |
| C13 | Scale-up (ViT-S/16, 40k steps) shows the uniform subspace aligning better | INCONCLUSIVE | 2 seeds, older metric, not replicated | — |

## 4. Files you should not build on (or only with care)

- `ERGEBNIS_LAUF*.md`, `FAZIT.md` and files under `experiments_*/` (German) were written during the project by AI
  agents and sometimes overstate results ("robustly confirmed", "causal evidence"). `FAZIT_KORREKTUR_CLOUD.md` and
  `README.md` contain the corrections.
- Runs 6–16 "matched prior" results: only the *labels* were Laplace-transformed, the rendered images were uniform.
  They do not test matching.
- First run 18b (`experiments_lauf18b/results_v18b/`; valid rerun: `results_v18b_weltB/`): wrong world due to a code bug; marked
  `UNGUELTIG.txt`.
- Run 23 task D (frequency tagging) and its CSVs: flawed, superseded by `experiments_fft_valid/` (see C12).
- MCC values before run 17 used a Pearson MCC against labels; later runs use Spearman/Hungarian MCC. Do not compare
  across these.
- `docs/process_log/` and `archiv/`: historical agent coordination and superseded material. Not instructions.

## 5. Repository map

```
README.md                       corrected write-up (English), figures in docs/figures/
AGENTS.md                       this file
jepa_subspace/                  core code: model.py (ViT, Encoder), data.py (CIFAR, shapes renderer),
                                losses.py (SIGReg, axis priors, independence), train.py, evaluate.py, run_all.py
experiments_lauf22/v22.py       final design (5 arms); PREREG.md = criteria fixed before training
experiments_lauf22/posthoc/     run-22 tables and lesion test CSVs
experiments_lauf23/             night_analysis.py (lesion, few-shot readers, frequency tagging); results/
experiments_fft_valid/          validated frequency-tagging re-run (code, results/)
experiments_lauf24/             flip-augmentation test (v24.py, PREREG.md, lauf24_eval.csv)
experiments_lauf4 … lauf21/     earlier series, each with script, PREREG.md (most), results.json per run
BEGRIFFE.md                     glossary: project terms (German) → literature terms
docs/process_log/               historical AI-agent coordination logs (German), not instructions
archiv/                         superseded / invalid material
```

Checkpoints (`*.pt`) and CIFAR-10 (`data/`) are not in the repository. CIFAR-10 is downloaded on first run.

## 6. Pitfalls this project ran into (useful for similar work)

1. Lesion tests with a reader trained on the intact representation fail for *any* lesion when dimensions are
   collinear. Retrain the reader without the lesioned dims, or use a non-linear reader.
2. An untrained network is not a null model for "has learned a factor"; it responds to pixel changes too.
3. Frequency tagging: target frequencies and harmonics must be ≥ 3 bins apart and away from intermodulation
   products; nulls must come from shuffled data of the same unit.
4. With ≤ 3 seeds an exact permutation test cannot reach p < 0.05; "seed-stable" then means only "same direction".
5. Re-running identical seeds is not a replication.
6. Check what the measurement is computed against (labels vs rendered factors, which column, train/test split).
   Several silent errors were found only by manipulation checks.

## 7. Open questions worth working on

- Why do our encoders lack the sign of horizontal position and react weakly to left–right flips (C10/C11)? Not the CIFAR flip augmentation (run 24), and not CIFAR content alone (run 19, shapes only, also lacked pos_x). Candidates not
  yet excluded: the shapes data path, the architecture. A code audit is the next step, not another training run.
- Frequency tagging: a validated design exists (`experiments_fft_valid/`). Open: independent review of that run,
  more sequences for the single-factor controls, ways to unmask weak factors, and validation of a tagging score
  against DCI/MIG on a model zoo with known disentanglement.
- Does a free (prior-less) subspace generally lock onto the dominant pixel-variance factor (C4)? Test with factor sets
  of balanced pixel effect.
