"""Lauf 24 (Cloud, 07.12.): pos_x riddle. Hypothesis: the random HORIZONTAL flip in the CIFAR augmentation
(aug_natural) makes the shared encoder left-right invariant, so h only keeps |pos_x| (distance to the centre).

Same code path as Lauf 22 (imports v22: preset, regularizer, Hungarian MCC), condition baseline only.
The flip of aug_natural is set by the environment variable LAUF24_FLIP:
  h    = horizontal flip (original; reference = Lauf 22 baseline s0-s4, not re-run)
  none = no flip
  v    = vertical flip instead of horizontal (control: the invariance should move from pos_x to pos_y)
Usage (PowerShell):  $env:LAUF24_FLIP="none"; python -u -m experiments_lauf24.v24 --preset v24 --amp --out experiments_lauf24/results_none
"""
import os
import torch
import torch.nn.functional as F

import experiments_lauf22.v22 as V22  # noqa: F401  (registers preset v22, regularizer, MCC)
import jepa_subspace.train as T
from jepa_subspace import run_all

MODE = os.environ.get("LAUF24_FLIP", "h")
assert MODE in ("h", "none", "v"), MODE


def aug_natural(x):
    """Copy of jepa_subspace.data.aug_natural; only the flip axis differs (MODE)."""
    n, _, h, w = x.shape
    device = x.device
    scale = torch.empty(n, device=device).uniform_(0.35, 1.0)
    side = scale.sqrt()
    tx = (torch.rand(n, device=device) * 2 - 1) * (1 - side)
    ty = (torch.rand(n, device=device) * 2 - 1) * (1 - side)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    one = torch.ones_like(flip)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = side * (flip if MODE == "h" else one)
    theta[:, 1, 1] = side * (flip if MODE == "v" else one)
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (n, 3, h, w), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    apply = (torch.rand(n, 1, 1, 1, device=device) < 0.8).float()
    b = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    c = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    s = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    xj = x * b
    xj = (xj - xj.mean((1, 2, 3), keepdim=True)) * c + xj.mean((1, 2, 3), keepdim=True)
    xj = (xj - xj.mean(1, keepdim=True)) * s + xj.mean(1, keepdim=True)
    x = apply * xj + (1 - apply) * x
    g = (torch.rand(n, 1, 1, 1, device=device) < 0.2).float()
    x = g * x.mean(1, keepdim=True).expand_as(x) + (1 - g) * x
    return x.clamp(0, 1)


T.aug_natural = aug_natural
print(f"[lauf24] CIFAR flip mode = {MODE}", flush=True)

run_all.PRESETS["v24"] = dict(run_all.PRESETS["v22"], conditions=["baseline"], seeds=[0, 1, 2])
run_all.PRESETS["v24_smoke"] = dict(run_all.PRESETS["v22_smoke"], conditions=["baseline"])

if __name__ == "__main__":
    run_all.main()
