# Distribution-Shaped Subspaces in LeJEPA: A Negative Result on Prior-Induced Specialisation

**Independent Researcher** · December 2026

---

## Abstract

LeJEPA regularises every embedding dimension towards an isotropic Gaussian (SIGReg), which is provably a good
choice when downstream tasks are unknown. The brain, by contrast, is neither isotropic nor Gaussian. It is sparse,
heavy-tailed and organised into specialised areas. This project asked a simple question. **If parts of the latent
space are given their own target distribution, and that rule is applied only to one type of training data, do
specialised "areas" emerge?**

We implemented the idea in a small ViT-based LeJEPA trained jointly on CIFAR-10 and a synthetic *shapes* dataset with
five known factors (scale, x/y position, hue, background). We ran 24 experiment series with preregistered criteria
and exact permutation tests over seeds. The findings are:

1. In the earlier 5-dim setup, a dedicated subspace without any prior collapsed; any per-axis prior prevented this.
   This is the known anti-collapse role of the regulariser. In the final setup (run 22), where the subspace's CIFAR
   rows were pinned, a subspace without prior did not collapse.
2. Matching the prior's shape to the true factor distribution gave **no detectable** improvement in factor alignment
   (p = 0.49 and p = 0.79). The test had limited power (see Limitations).
3. A data-type-routed, prior-shaped subspace does **not** become a specialised area. It holds a *redundant copy* of
   information that is also present elsewhere in the representation. It also costs 4.7–6.0 points of CIFAR-10
   linear-probe accuracy (p = 0.031, 5/5 seeds).
4. No benefit of order could be obtained without labels: axes found by ICA are worse than raw z. Aligning z with
   4,000 extra labels helps a few-shot reader, but that is the value of the extra labels, not of order.
5. A side result: a flip augmentation on the natural-image stream erases the corresponding position factor of the
   *synthetic* images in the shared encoder.
6. A first frequency-tagging analysis (each factor oscillates at its own frequency, read out by FFT per unit) was
   flawed. A post-hoc re-run with a validated design works on artificial units with known answers. On our four small
   encoders it shows reduced left–right sensitivity and hue × background intermodulation; these observations are
   limited to these models.

**Keywords:** JEPA; LeJEPA; SIGReg; disentanglement; latent priors; subspaces; independent component analysis;
negative result

---

## 1 Introduction

Joint-Embedding Predictive Architectures (JEPA) learn representations by predicting the embedding of one view from
another. LeJEPA [1] adds a single regulariser, SIGReg, that pushes the embedding distribution towards an isotropic
Gaussian. The authors argue this is optimal when the downstream task is unknown.

**Origin of the idea.** ¹ The starting point was the observation that biological representations are not isotropic.
Neural activity is sparse and heavy-tailed, and the cortex is divided into specialised areas. Classic work showed that
imposing only sparsity yields V1-like edge filters [2]. That led to the hypothesis below.

> *Split the latent space into subspaces. Give each subspace its own target distribution (e.g. uniform = "factorised",
> Laplace = "sparse"). Apply each rule only to one type of data. Specialised subspaces, like brain areas, should
> emerge instead of a single all-rounder.*

The data-type split was meant to supply the extra information that unsupervised disentanglement provably needs [3].

**Relation to prior work.** Non-Gaussian marginals make independent axes identifiable in linear ICA [4]. Without
supervision or inductive biases, disentanglement is not reliably learnable [3]. Prior choice in VAEs has been
studied [5]. Two 2026 works are directly related:
- Klindt, LeCun & Balestriero [6] show that LeJEPA linearly recovers latent world variables under certain conditions.
  They also show that the Gaussian is the unique latent distribution for which this holds. This is an a-priori reason
  to expect our non-Gaussian priors to fail.
- SD-JEPA [7] splits a JEPA latent space into subspaces with separate regularisers.

**Contributions.**
1. A per-axis, distribution-shaped variant of SIGReg (Epps–Pulley test per axis) for a routed subspace.
2. An evaluation across 24 series, mostly preregistered, that separately tests collapse prevention, prior matching,
   data-type routing, redundancy, and the value of order.
3. A map of which effects were observed here and which of them are already known.

¹ *The idea arose in conversation while learning about LeJEPA. The thought that "the brain is not normally
distributed" turned into the question whether a distribution could act as a specialty.*

---

## 2 Method

### 2.1 Model and data

- **Encoder:** ViT-Tiny (patch 4, dim 192, depth 6, 32×32 input) → backbone features **h** (192-d) → MLP projector →
  embedding **z** (256-d). A JEPA predictor maps one view's z to another's.
- **Data:** every batch mixes CIFAR-10 (128 images, SimCLR-style augmentations) and synthetic *shapes* (128 images;
  circle, square or triangle with five continuous factors: scale, pos_x, pos_y, hue, background).
- **Training:** 5,600 steps, AdamW, bf16 autocast, on one consumer GPU (~30 min per run).

### 2.2 The subspace rule

z is split into an isotropic part (240 dims, SIGReg on all data) and a **subspace** (16 dims). On the **shapes rows
only**, each subspace axis is pushed towards a target marginal by a per-axis Epps–Pulley test. An independence term
(shuffle test) acts across axes. CIFAR rows of the subspace are pinned to zero mean and unit variance so that the
subspace cannot trivially collapse on them.

| Arm | Subspace rule |
|---|---|
| `baseline` | none (plain LeJEPA) |
| `split_free` | separate subspace, no prior |
| `split_uniform` | uniform prior, shapes only (**the original idea**) |
| `split_laplace` | Laplace prior, shapes only |
| `split_uniform_all` | uniform prior on all data (tests whether routing by data type matters) |

Earlier series (runs 4–21) tested a 5-dim version with a linear factor head. They added a predictor conditioned on
the true factor change δ, "matched" priors in a world where scale and background follow a truncated Laplace
distribution, and a cross-independence regulariser.

### 2.3 Measurements

- **Factor alignment:** mean correlation coefficient (MCC) with Hungarian matching between subspace axes and factors.
- **Information content:** linear (ridge) and MLP probes from the subspace, from the rest of z, and from h.
- **Generalist quality:** CIFAR-10 linear-probe accuracy on h.
- **Lesion test:** silence the subspace and compare with 20 random 16-dim slices. This was done with readers trained
  on the intact z (preregistered) and with readers retrained without the silenced dims (robustness check).
- **Few-shot readers:** ridge regression from 20 / 50 / 200 labels on raw z, on ICA-rotated z (no labels), on z
  aligned with 4,000 labels, and on h.
- **Frequency tagging:** all five factors are swept sinusoidally *at the same time*, each at its own frequency
  (scale 7, pos_x 11, pos_y 13, hue 17, background 23 cycles per sweep; 8 sweeps of 1,024 images). The FFT of every
  dimension was meant to show which factor drives it. The idea is borrowed from frequency tagging in neuroscience.
  This analysis turned out to be flawed (Section 3.4).

For the main runs, criteria were written down before the run (`experiments_*/PREREG.md`). Several analyses were added
or changed afterwards; they are marked as *post hoc* below. Arms are compared paired by seed with exact
sign-permutation tests (5 seeds → 32 permutations, smallest one-sided p = 0.031). No correction for multiple
comparisons was applied.

---

## 3 Results

### 3.1 Earlier setup: a prior prevents collapse, its shape showed no detectable effect

In the earlier 5-dim setup (runs 17–20, no pinning of CIFAR rows), the dedicated subspace collapsed without any prior
onto a few heavy-tailed axes (excess kurtosis +67 to +120), and factor alignment dropped (p = 0.018, 3 vs 5 seeds).
Any prior prevented this. In run 22 the free subspace did not collapse in this way (Section 3.2), so this finding
depends on the setup.

Matching the prior's shape to the true factor distribution showed no detectable benefit:
- Laplace world, matched vs uniform prior: +0.015 MCC, p = 0.49 (run 18). With δ-conditioned predictor: p = 0.79
  (run 18b).
- A Gaussian target did not differ from a uniform one (p = 0.91).
- One comparison went the other way: in the *uniform* world, the mixed prior beat the uniform prior (p = 0.048
  without δ, p = 0.016 with δ). Run 18b part 1 reused the same seeds, so this is not an independent replication, and
  in run 20 the difference reversed (0.319 vs 0.355). We treat it as unconfirmed.

Non-significant results here mean "no effect detected", not "no effect": with 5 seeds and the weak Laplace
manipulation (see Limitations), small effects would be missed. The earlier impression that matching helped came from
runs in which only the *labels*, not the rendered images, followed a Laplace distribution.

### 3.2 The original idea: a data-type-routed subspace (run 22)

![Figure 1](docs/figures/fig1_lauf22.png)

**Figure 1:** Run 22, five arms × five seeds; each dot is one seed, the black tick is the median.
**(a)** Alignment of the 16 subspace dims with the five shape factors (MCC; for `baseline`, the same 16 dims of an
unsplit z). **(b)** CIFAR-10 linear-probe accuracy on h.

| Arm | Subspace MCC | CIFAR-10 probe (h) | Subspace kurtosis |
|---|---|---|---|
| LeJEPA (baseline) | 0.139 | 0.636 | +0.13 |
| free subspace | **0.205** | 0.634 | +4.2 |
| uniform subspace | 0.120 | 0.579 | −1.11 |
| Laplace subspace | 0.138 | 0.588 | +1.33 |
| uniform prior, all data | 0.142 | 0.575 | −1.32 |

Results against the preregistered criteria:
- **P1 (rule takes effect):** met for the uniform prior; the Laplace prior reaches only half of its target kurtosis.
- **P2 (better alignment than baseline and free subspace):** **not met.** The uniform subspace is below the baseline
  in 4/5 seeds and below the free subspace in 5/5 seeds.
- **P3 (CIFAR loss ≤ 3 points):** **not met.** Every prior costs 4.7–6.0 points (p = 0.031).
- **P4 (lesion shows a specialised area):** formally met, but not robust. Silencing the uniform subspace hurt a
  *fixed* linear reader about twice as much as a random slice (5/5 seeds). That reader, however, collapses for *any*
  lesion, because the dimensions of z are strongly collinear. With an MLP reader, or with a reader retrained without
  the silenced dims (post hoc), the subspace carries no exclusive information. Removing it costs about 0.004 R²,
  about the same as a random slice (0.003).

The **free subspace without any prior** has the highest MCC: +0.066 over the baseline (5/5 seeds, p = 0.031), at no
CIFAR cost. This is not better sorting of all factors. Almost the whole gain comes from one factor: the matched
correlation with the background rises from 0.30 to 0.65, while scale, position and hue barely change. About 9 of the
16 dims correlate with the background at |r| > 0.5, and the subspace is strongly heavy-tailed (kurtosis +4.2).

A plausible reading (not tested separately): without the isotropy pressure of SIGReg on the shapes rows, the subspace
follows the largest source of variation in the shapes images. That is the background colour, which fills most of
the image. The result resembles a principal-component direction, not a disentangled code. The subspace holds
redundant copies of one factor, not an exclusive area. Earlier runs confirm the
redundancy: with MLP probes, hue and background are readable with R² ≈ 1.0 both from the prior-shaped dims and from
the free dims. A regulariser that enforces independence between the two (run 21) could not remove the copy.

### 3.3 Does order help? (run 23)

![Figure 2](docs/figures/fig2_order_flip.png)

**Figure 2:** **(a)** Run 23: ridge readers trained on *n* labelled shapes, with test R² clipped at 0 and averaged over
five factors, 20 draws and all 25 run-22 models. "z + label alignment" uses 4,000 extra labels to rotate z onto the
factors before the few-shot reader is trained. **(b)** Run 24: linear R² of pos_x and pos_y from h under three CIFAR
flip augmentations (default: 5 seeds from run 22; other arms: 3 seeds).

| Reader | n = 20 | n = 50 | n = 200 |
|---|---|---|---|
| z (raw) | 0.11 | 0.26 | 0.39 |
| one ICA axis of z (no labels) | 0.02 | 0.03 | 0.05 |
| z aligned with 4,000 labels | **0.45** | 0.50 | 0.52 |
| h (backbone) | 0.26 | 0.37 | **0.56** |

- **Order could not be obtained without labels.** The one reader that uses no labels for its ordering, a single ICA
  axis, is worse than raw z in 25/25 models. ICA does not find factor axes in z.
- **The "aligned z" row is not a fair test of order.** Its rotation was fitted with 4,000 labels. At n = 20 it
  therefore uses about 200 times more labels than the raw-z reader. Its advantage (hue and background at R² ≈ 0.98
  against 0.26) mainly shows the value of those extra labels. It is an upper bound, not evidence that order learned
  by the model would help.
- **h vs z says nothing about order.** Neither h nor z is ordered. h is read better than z because the projector
  discards information, a known effect of projector heads [14].
- Taken together, run 23 found no benefit of order that the model could provide by itself. This is consistent with
  the reported limited downstream benefit of disentangled representations [3, 8, 9].

### 3.4 Frequency tagging: inconclusive because of a design flaw (run 23)

We tried to find out which dimensions respond to which factor by letting all five factors oscillate at the same time,
each at its own frequency, and reading every dimension's FFT. An independent review of this analysis found three
problems, and a follow-up check confirmed that they change the results:

- **Leakage between neighbouring frequencies.** Several tagged frequencies and their harmonics sit in adjacent FFT
  bins (e.g. pos_x 2f = 22 next to background 23; pos_x 3f = 33 next to hue 2f = 34). With the Hann window, a strong
  background response leaks into the pos_x harmonic bins. In a simulation, a dimension that responds only to the
  background was counted as a "pos_x harmonic" response.
- **Intermodulation.** When a dimension combines two factors non-linearly, sum and difference frequencies appear.
  Some land exactly on target bins, e.g. 2·hue − background = 11 (the pos_x frequency) and 2·background − scale = 39
  (pos_y 3f).
- **The preregistered null was implemented wrongly.** The untrained-network "null" was computed on the unshuffled
  sweeps, so it contained real stimulus responses. Its 99th percentile (SNR 6,505) was a signal level, not a noise
  level, and nothing passed it.

**The follow-up check (post hoc):** with a rectangular instead of a Hann window, which removes the leakage between
bins at integer frequencies but not the intermodulation, the share of dimensions responding to scale rose from about
5 % to 37 %, and to pos_x from about 6 % to 38 %. Results that move this much with the window choice cannot be
interpreted. We therefore draw **no conclusions** about which dimensions encode which factor from this analysis. An
earlier draft of this section did; it was withdrawn.

Two observations hold under both windows but are descriptive only: an untrained network (n = 1) has at least as many
dimensions responding to the colour factors as the trained ones, so a response to a factor is not evidence that the
network has *learned* it; and responses are spread over many dimensions rather than concentrated in a few.

A sound version would choose frequencies so that no harmonic lies within ±3 bins of another target bin and no
low-order intermodulation product hits a target bin, sweep each factor alone as a control, and compute the null on
shuffled sweeps. The approach is not new: frequency tagging and intermodulation analysis are standard in vision
neuroscience [17], and SSVEP-style flicker has been applied to artificial neural networks [18]. Tagging several
*generative factors* at once as a disentanglement probe may not have been published, but our implementation is not a
valid test of it.

### 3.4b Frequency tagging, re-run with a validated design (post hoc)

After the flawed attempt, an independent agent re-implemented the method with a collision-free frequency plan (all
target bins and harmonics ≥ 3 bins from each other and from every intermodulation product up to order 3; rectangular
window), a shuffled-order null of the same unit with FDR control, single-factor control sweeps, and a positive control
on artificial units with known answers. Code and tables: `experiments_fft_valid/`.

**Scope.** Models: four ViT-Tiny LeJEPA encoders from run 22 (baseline and uniform subspace, 2 seeds each; trained
5,600 steps on CIFAR-10 + our shapes), one untrained encoder of the same architecture, and raw pixels. Factor sets:
(1) shape geometry (scale, position, rotation, aspect ratio; fixed colours; rotation and aspect ratio did not vary in
training), (2) photo operations on CIFAR-10 images (brightness, contrast, blur, rotation, zoom), (3) the original
shapes factors with balanced ranges. All statements below refer only to these models and stimuli. No other
architecture, training recipe or dataset was tested.

![Figure 3](docs/figures/fft_explained.png)

**Figure 3:** How the method reads out a single unit. Each factor oscillates at its own frequency; solid lines mark
each factor's frequency f, dotted lines 2f. **(a)** An artificial unit computed as scale + |pos_x − centre| plus noise:
peaks appear at scale f and pos_x 2f, as expected. **(b)** One unit of h from a trained encoder (baseline, seed 0),
selected for the strongest pos_x 2f response; it is an illustration, not a typical unit. **(c)** The same unit with
the image order shuffled: no peaks.

![Figure 4](docs/figures/fig3_fft_valid.png)

**Figure 4:** Share of units of h with a confirmed response at f, 2f and 3f, for raw pixels, the untrained encoder and
the four trained encoders (mean), for the three factor sets.

**Method checks.**
- Artificial units: one-unit-per-factor codes, random mixing weights (r = 0.9999), the 2f peak of |x|, the 2f peak of
  x² and all 20 x·y intermodulation peaks were recovered, with zero false positives. At the highest noise level,
  x·y was found in 2 of 20 cases.
- Shuffled data of a trained encoder: 0 confirmed responses.
- A phase-consistency criterion was added during the analysis (a response counts only if its phase follows the
  factor's phase across the 8 sequences). It removed several peaks that were intermodulation products, e.g. a
  "pos_x at 3f" peak equal to −4·hue + background.

**Observations** (share of units of h, trained = mean of four encoders):
- Shape geometry set: trained encoders show pos_x at f in 0 % and at 2f in 25 % of units, rotation at f in 1 % and at
  2f in 70 %; pos_y at f in 85 %, scale at f in 99 %. The untrained encoder shows scale at f in 98 % and no confirmed
  position or rotation response.
- A separate measurement on CIFAR-10 test images: a horizontal flip changes h by 0.12–0.34 times as much as a vertical
  flip in the trained encoders, and by 1.3–1.4 times as much in the untrained encoder.
- Original shapes set: an intermodulation peak between hue and background appears in 86 % of trained units, 4 % of
  untrained units and 0 % of pixel units; scale × background in 47 % of trained units and 0 % of the references.
- Photo-operation set: almost every unit of every model, including the untrained one and pixels, responds to every
  factor; this set does not separate the models.

A 2f-only response to a factor is what a unit that depends on the distance from the centre (not the side) would
produce; Figure 3a shows this for an artificial unit. Whether the same mechanism underlies Figure 3b is not tested.
The cause of the reduced left–right sensitivity is not known: run 24 rules out the CIFAR flip augmentation.

**Limits.**
- Weak factors are masked by higher-order products of strong ones: simultaneous and single-factor maps agree for
  strong factors (r = 0.85–0.95) but not for weak ones (r = 0.09–0.50).
- Single-factor sweeps used one sequence only.
- The specificity score is not a disentanglement measure (an untrained encoder that responds to one factor scores
  1.0).
- With the original, unbalanced ranges, conclusions of the first attempt did not reproduce.
- One post-hoc run, not independently reviewed.

### 3.5 Augmentations erase position across data types (run 24)

In none of the models measured here did h encode the *sign* of the horizontal shape position (R² ≈ 0.00). Training with *vertical* instead of
horizontal flips on the CIFAR stream removes the vertical position of the shapes from h as well: pos_y drops from
0.83 to 0.01 (3/3 seeds), even though the shapes themselves are never flipped. In this setup, the invariance learned
on one data type transferred to the other through the shared encoder.

Removing the horizontal flip, however, does **not** restore pos_x. An earlier shapes-only run (run 19) also learned
pos_y but not pos_x, even with transposed images (that run used a different, δ-conditioned code path). The pos_x
gap is therefore not explained by the image axis or by the flip augmentation. Its cause remains open. A code-level audit of the data and δ path would be the next step.

### 3.6 Scale-up

With a ViT-S/16 at 96 px (2 seeds, older alignment metric), the uniform subspace aligned better than the baseline
(0.25 vs 0.10 at 40k steps). The CIFAR cost stayed at about 11 points. With n = 2 no exact test can reach p < 0.05.
Run 22 (smaller model, new metric) showed no such gain, but it was not a replication of this setup, so the scale-up
result is unconfirmed either way.

---

## 4 Discussion

**What did not work, and why that is plausible.** The core hypothesis was that the shape of a latent distribution
plus routing by data type creates specialised areas. In this setup it did not hold. Known theory offers plausible
reasons (we did not test them directly):
- A per-axis marginal constrains each axis but not which mixture of factors lands on it. Identifiability via
  non-Gaussianity [4] requires the true sources to be non-Gaussian *and* mixed linearly, which is not the case for
  rendered images.
- For LeJEPA specifically, [6] shows that, for worlds with stationary additive-noise dynamics, the Gaussian is the
  unique latent distribution under which linear recovery of the latent variables works.
- A network optimised end to end has no built-in reason to store information exclusively in one place; distributed,
  redundant codes are common [10].

**Independent review.** An independent reviewer agent, which took no part in the experiments, checked every result
file against the literature. Its verdict was that nothing here is reliably new to science. Collapse prevention [11],
δ as weak supervision [12, 13], projectors discarding information [14], and augmentation-induced invariance [15] are
all known. The combination "per-axis target distribution inside SIGReg" appears to be unpublished. Its outcome is a
negative result consistent with [6].

---

## 5 Limitations

- Small model (ViT-Tiny), short runs (5.6k steps), one synthetic dataset with five factors.
- 3–5 seeds per arm; the scale-up used 2 seeds. Many tests were run without correction for multiple comparisons, so
  single p-values near 0.05 should be read with caution.
- Several analyses (lesion robustness check, part of the few-shot design) were chosen after seeing data. The
  frequency-tagging analysis was flawed and is reported only as such.
- In the Laplace world the scale factor varied by only 0.3–0.5 px in the image, so the matching test rests mostly on
  the background factor.
- The brain analogy motivated the idea; it is not a tested claim.

---

## 6 Repository

```
jepa_subspace/          core code: model (ViT + projector), data (CIFAR + shapes), losses (SIGReg, axis priors),
                        training loop, evaluation
experiments_fft_valid/  valid frequency-tagging re-run (code, tables, figures)
experiments_lauf*/      one folder per experiment series: script, PREREG.md (criteria written before the run),
                        results (results.json, logs), evaluation CSVs
ERGEBNIS_LAUF*.md       short result notes per series (German)
BEGRIFFE.md             glossary mapping project terms to literature terms (German)
docs/process_log/       historical logs of the AI agents that ran the experiments (German; not instructions)
archiv/                 superseded and invalid material, kept for transparency
```

`AGENTS.md` gives a compact, machine-oriented list of all claims with their status and evidence.

**Reproduce run 22** (one GPU, ~12.5 h for 25 runs; CIFAR-10 is downloaded to `data/` on first use):

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch numpy scipy matplotlib
python -u -m experiments_lauf22.v22 --preset v22_smoke --out experiments_lauf22/results_smoke   # quick check
python -u -m experiments_lauf22.v22 --preset v22 --amp --out experiments_lauf22/results_v22
```

Post-hoc analyses (lesion test, few-shot readers, frequency tagging) are in `experiments_lauf23/night_analysis.py`.
Their outputs are in `experiments_lauf22/posthoc/` and `experiments_lauf23/results/`.

---

## References

[1] R. Balestriero, Y. LeCun. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* 2025. [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
[2] B. Olshausen, D. Field. *Emergence of simple-cell receptive field properties by learning a sparse code for natural images.* Nature 381, 1996. [doi:10.1038/381607a0](https://doi.org/10.1038/381607a0)
[3] F. Locatello et al. *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations.* ICML 2019. [arXiv:1811.12359](https://arxiv.org/abs/1811.12359)
[4] A. Hyvärinen, E. Oja. *Independent component analysis: algorithms and applications.* Neural Networks 13, 2000. [doi:10.1016/S0893-6080(00)00026-5](https://doi.org/10.1016/S0893-6080(00)00026-5)
[5] E. Mathieu et al. *Disentangling Disentanglement in Variational Autoencoders.* ICML 2019. [arXiv:1812.02833](https://arxiv.org/abs/1812.02833)
[6] D. Klindt, Y. LeCun, R. Balestriero. *When Does LeJEPA Learn a World Model?* 2026. [arXiv:2605.26379](https://arxiv.org/abs/2605.26379)
[7] L. Thil, J. Read, R. Kaddah, G. Doquet. *Subspace-Decomposed JEPAs: Disentangling Progression and Content in Latent World Models.* 2026. [arXiv:2605.31111](https://arxiv.org/abs/2605.31111)
[8] S. van Steenkiste et al. *Are Disentangled Representations Helpful for Abstract Visual Reasoning?* NeurIPS 2019. [arXiv:1905.12506](https://arxiv.org/abs/1905.12506)
[9] M. Montero et al. *The Role of Disentanglement in Generalisation.* ICLR 2021. [ICLR 2021](https://iclr.cc/virtual/2021/poster/3173)
[10] A. Morcos et al. *On the importance of single directions for generalization.* ICLR 2018. [arXiv:1803.06959](https://arxiv.org/abs/1803.06959)
[11] L. Jing et al. *Understanding Dimensional Collapse in Contrastive Self-supervised Learning.* ICLR 2022. [arXiv:2110.09348](https://arxiv.org/abs/2110.09348)
[12] Q. Garrido et al. *Self-supervised learning of Split Invariant Equivariant representations.* ICML 2023. [arXiv:2302.10283](https://arxiv.org/abs/2302.10283)
[13] F. Locatello et al. *Weakly-Supervised Disentanglement Without Compromises.* ICML 2020. [arXiv:2002.02886](https://arxiv.org/abs/2002.02886)
[14] F. Bordes et al. *Guillotine Regularization: Why removing layers is needed to improve generalization in Self-Supervised Learning.* 2022. [arXiv:2206.13378](https://arxiv.org/abs/2206.13378)
[15] T. Xiao et al. *What Should Not Be Contrastive in Contrastive Learning.* ICLR 2021. [arXiv:2008.05659](https://arxiv.org/abs/2008.05659)
[16] J. Hewitt, P. Liang. *Designing and Interpreting Probes with Control Tasks.* EMNLP 2019. [arXiv:1909.03368](https://arxiv.org/abs/1909.03368)
[17] A. Norcia et al. *The steady-state visual evoked potential in vision research: A review.* Journal of Vision 15(6), 2015. [PubMed](https://pubmed.ncbi.nlm.nih.gov/26024451/)
[18] E. Böge et al. *Adapting the Biological SSVEP Response to Artificial Neural Networks.* 2024. [arXiv:2411.10084](https://arxiv.org/abs/2411.10084)
