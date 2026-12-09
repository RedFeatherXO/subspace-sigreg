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

1. Some per-axis prior is needed to stop a dedicated subspace from collapsing. This is the known anti-collapse role
   of the regulariser.
2. Matching the prior's shape to the true factor distribution does **not** improve factor alignment
   (p = 0.49 and p = 0.79).
3. A data-type-routed, prior-shaped subspace does **not** become a specialised area. It holds a *redundant copy* of
   information that is also present elsewhere in the representation. It also costs 5–6 points of CIFAR-10
   linear-probe accuracy (p = 0.031, 5/5 seeds).
4. Axis-aligned order would help a reader with very few labels, but only if labels supply that order. Order found
   without labels (ICA) is worse than none.
5. A side result: a flip augmentation on the natural-image stream erases the corresponding position factor of the
   *synthetic* images in the shared encoder.
6. Frequency tagging (each factor oscillates at its own frequency, read out by FFT per dimension) shows that factor
   information is spread over many dimensions. Even an untrained network responds strongly to colour factors, so a
   response alone does not show learning.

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
2. A preregistered evaluation across 24 series that isolates collapse prevention, prior matching, data-type routing,
   redundancy, and the value of order.
3. An honest map of which effects are real and which are already known.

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
  dimension then shows which factor drives it: a peak at f means a roughly linear response, peaks only at 2f or 3f a
  non-linear one (e.g. a response to |pos_x|). The idea is borrowed from frequency tagging in neuroscience.

All criteria were written down before each run (`experiments_*/PREREG.md`). Arms are compared paired by seed with
exact sign-permutation tests (5 seeds → 32 permutations, smallest one-sided p = 0.031).

---

## 3 Results

### 3.1 A prior is needed, but its shape does not matter

Without any prior, the dedicated subspace collapses onto a few heavy-tailed axes (excess kurtosis +67 to +120). Factor
alignment then drops (p = 0.018). Any prior prevents this.

Matching the prior's shape to the true factor distribution, however, brings nothing:
- Laplace-world, matched vs uniform prior: +0.015 MCC, p = 0.49 (run 18). With δ-conditioned predictor: p = 0.79
  (run 18b).
- A Gaussian target is as good as a uniform one (p = 0.91).

The earlier impression that matching helped came from runs in which only the *labels*, not the rendered images,
followed a Laplace distribution.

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
  the silenced dims, the subspace carries no exclusive information. Removing it costs 0.004 R², the same as a random
  slice.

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

- With 20 labels, axis-aligned z reads hue and background at R² ≈ 0.98, against 0.26 for raw z. Order is therefore
  valuable *when it is given*.
- Order that ICA finds without labels is worse than no order, in 25/25 models.
- The unordered backbone h beats raw z at every label count. This matches the literature on the limited downstream
  benefit of disentanglement [3, 8, 9].
### 3.4 Frequency tagging: which dimensions respond to which factor? (run 23)

![Figure 3](docs/figures/fig3_fft.png)

**Figure 3:** Frequency tagging on z. **(a)** Share of the 256 dimensions whose FFT shows a peak at the factor's own
frequency. **(b)** Number of dimensions that respond only at the 2nd or 3rd harmonic (a non-linear response). Blue
dots: the 25 trained run-22 models (black tick = median). Open diamond: the same network with random weights. A
dimension counts as responding if its peak exceeds an SNR of 10 in at least 6 of 8 sweeps.

The method works as an instrument. On DINOv2 features it places peaks exactly on the tagged frequencies, and
random projections or raw pixels show none. On our models it gives four results:

- **Responses are spread out, not localised.** In a trained z, 42 % of all dimensions respond to the background and
  27 % to hue, but only 5–7 % to scale and pos_x and 1 % to pos_y. No small group of "factor dimensions" exists.
  This matches the redundancy found in Section 3.2.
- **An untrained network responds even more strongly** (background 90 %, hue 51 %). A changing colour changes almost
  every pixel, so random features follow it. Training *reduces* the colour response of z. Responding to a factor is
  therefore not evidence that the network has *learned* it.
- **No order without labels.** ICA components of z are not more factor-specific than random rotations of the same
  whitened space (per-model p = 0.28–1.0).
- **Non-linear codes.** pos_x appears mainly at the harmonics (≈ 94 dims at 2f/3f against ≈ 7 % at f). This fits the
  finding that h encodes the distance from the centre, |pos_x|, but not the sign. The untrained network shows even more
  pos_x harmonics (198 dims), so this pattern comes from the architecture and the pixels, not from training. Scale
  shows no harmonics at all. The hypothesis that scale is hidden in a non-linear code was not supported.

**A methodological pitfall.** The preregistered threshold was the 99th percentile over two null models: shuffled
time order and the untrained network. Because the untrained network reacts so strongly, that threshold reached an SNR
of 6,505, and *no* dimension passed. All numbers above therefore use only the shuffled-order null (SNR 10), a
threshold chosen after the fact. An untrained net is no valid null model for "the network has learned this factor".

### 3.5 Augmentations erase position across data types (run 24)

h never encodes the *sign* of the horizontal shape position (R² ≈ 0.00). Training with *vertical* instead of
horizontal flips on the CIFAR stream removes the vertical position of the shapes from h as well: pos_y drops from
0.83 to 0.01 (3/3 seeds), even though the shapes themselves are never flipped. The invariance learned on one data type
transfers to the other through the shared encoder.

Removing the horizontal flip, however, does **not** restore pos_x. An earlier shapes-only run (run 19) also learned
pos_y but not pos_x, even with transposed images. The pos_x gap is therefore tied to the factor, not to the image axis
or to the augmentation, and remains unexplained. A code-level audit of the data and δ path would be the next step.

### 3.6 Scale-up

With a ViT-S/16 at 96 px (2 seeds, older alignment metric), the uniform subspace aligned better than the baseline
(0.25 vs 0.10 at 40k steps). The CIFAR cost stayed at about 11 points. With n = 2 no exact test can reach p < 0.05,
and the effect did not replicate in run 22, so we treat it as unconfirmed.

---

## 4 Discussion

**What did not work, and why that is expected.** The core hypothesis was that the shape of a latent distribution plus
routing by data type creates specialised areas. It did not hold. The theory explains why:
- A per-axis marginal constrains each axis but not which mixture of factors lands on it. Identifiability via
  non-Gaussianity [4] requires the true sources to be non-Gaussian *and* mixed linearly, which is not the case for
  rendered images.
- For LeJEPA specifically, [6] shows the Gaussian is the distribution under which latent recovery works.
- A network optimised end to end has no reason to store information exclusively in one place. Redundancy is the
  default [10].

**Independent review.** An independent reviewer agent, which took no part in the experiments, checked every result
file against the literature. Its verdict was that nothing here is reliably new to science. Collapse prevention [11],
δ as weak supervision [12, 13], projectors discarding information [14], and augmentation-induced invariance [15] are
all known. The combination "per-axis target distribution inside SIGReg" appears to be unpublished. Its outcome is a
negative result consistent with [6].

**Methodological lessons** (all known in principle, but visible here):
- Manipulation checks caught two silent bugs: a wrong world assignment and a metric computed on the wrong column.
- PCA fitted on test data inflated a result from R² 0.001 to 0.54.
- Lesion tests with fixed readers are confounded by collinearity [16].
- With 2–3 seeds, exact tests cannot reach p < 0.05, so "seed-stable" means only "same direction".
- Result summaries written by AI assistants overstated findings several times ("robustly confirmed", "causal
  evidence"). A separate correction pass was necessary.

---

## 5 Limitations

- Small model (ViT-Tiny), short runs (5.6k steps), one synthetic dataset with five factors.
- 3–5 seeds per arm; the scale-up used 2 seeds.
- In the Laplace world the scale factor varied by only 0.3–0.5 px in the image, so the matching test rests mostly on
  the background factor.
- The brain analogy motivated the idea; it is not a tested claim.

---

## 6 Repository

```
jepa_subspace/          core code: model (ViT + projector), data (CIFAR + shapes), losses (SIGReg, axis priors),
                        training loop, evaluation
experiments_lauf*/      one folder per experiment series: script, PREREG.md (criteria written before the run),
                        results (results.json, logs), evaluation CSVs
ERGEBNIS_LAUF*.md       short result notes per series (German)
BEGRIFFE.md             glossary mapping project terms to literature terms (German)
archiv/                 superseded and invalid material, kept for transparency
```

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
