"""Lauf 22 (Cloud, 06.12.): back to the original idea (02_Herkunft_der_Idee.md).

Same code path as Lauf 1 (jepa_subspace.run_all / train): CIFAR + shapes mixed in every batch,
the subspace rule acts ONLY on the shapes samples (data-type split), the rest of z gets SIGReg
(isotropic, all data). Changes vs Lauf 1 (after independent review):
- z = 256 with a 16-dim subspace (64 is far above the ~7 intrinsic dims of the shapes data)
- arm split_laplace (heavy-tailed axes) and control arm split_uniform_all (rule on ALL samples:
  tests whether routing by data type matters)
- CIFAR rows of the subspace are pinned to zero mean / unit variance in all split arms, so they
  cannot collapse to a point (otherwise an "area" result would be true by construction)
- MCC via Hungarian assignment (the permutation search never finishes for wide subspaces)
Usage: python -u -m experiments_lauf22.v22 --preset v22 --amp --out experiments_lauf22/results_v22
"""
import torch
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # greedy fallback if scipy is missing in the venv
    import numpy as _np

    def linear_sum_assignment(cost):
        c = cost.copy(); rows, cols = [], []
        for _ in range(min(c.shape)):
            i, j = _np.unravel_index(_np.argmin(c), c.shape); rows.append(i); cols.append(j)
            c[i, :] = _np.inf; c[:, j] = _np.inf
        return _np.array(rows), _np.array(cols)

import jepa_subspace.train as T
import jepa_subspace.evaluate as E
from jepa_subspace import run_all

T.CONDITIONS["split_laplace"] = "laplace"
T.CONDITIONS["split_uniform_all"] = "uniform_all"

_orig_reg = T.regularizer


def regularizer(z_views, cfg, fac_dist, n_shapes):
    if fac_dist is None:
        return _orig_reg(z_views, cfg, fac_dist, n_shapes)
    rows = z_views.shape[1]
    total, parts = _orig_reg(z_views, cfg, "uniform" if fac_dist == "uniform_all" else fac_dist,
                             rows if fac_dist == "uniform_all" else n_shapes)
    if fac_dist != "uniform_all":  # pin CIFAR rows of the subspace (no collapse to a point)
        pin = 0.0
        for z in z_views:
            zc = z[n_shapes:, cfg["z_dim"] - cfg["fac_dim"]:]
            pin = pin + (zc.mean(0) ** 2).mean() + ((zc.std(0) - 1) ** 2).mean()
        pin = pin / len(z_views)
        total = total + pin
        parts["pin"] = float(pin)
    return total, parts


T.regularizer = regularizer


def mcc(z, f):
    c = E.abs_corr(z, f).cpu().numpy()
    r, k = linear_sum_assignment(-c)
    return float(c[r, k].mean())


E.mcc = mcc

COMMON = {"z_dim": 256, "fac_dim": 16, "shuffle_indep": True,
          "conditions": ["baseline", "split_free", "split_uniform", "split_laplace", "split_uniform_all"]}
run_all.PRESETS["v22"] = dict(COMMON, steps=5600, seeds=[0, 1, 2, 3, 4], ckpt_every=5600)
run_all.PRESETS["v22_smoke"] = dict(COMMON, steps=3, seeds=[0], ckpt_every=3, warmup_steps=1, log_every=1,
                                    batch_per_domain=16, n_views=2,
                                    eval_cifar_train=500, eval_cifar_test=200, eval_shapes=500)

if __name__ == "__main__":
    run_all.main()
