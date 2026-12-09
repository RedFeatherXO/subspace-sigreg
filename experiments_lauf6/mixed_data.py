"""Mixed-distribution shapes: scale + bg are Laplace, pos_x/pos_y/hue uniform (like toy2 KINDS).

Same renderer geometry as jepa_subspace.data.render_shapes, but factors are sampled from
mixed distributions and jittered stationary via the CDF trick. Used to test matched-vs-uniform
rules on real rendered images (on all-uniform shapes matched == uniform).
"""
import math

import torch

from jepa_subspace.data import _hsv_to_rgb, NUM_SHAPE_CLASSES

SQRT3 = math.sqrt(3.0)
B_LAP = 1.0 / math.sqrt(2.0)
# factor order: scale, pos_x, pos_y, hue, bg  (matching SHAPE_FACTORS)
KINDS = ["laplace", "uniform", "uniform", "uniform", "laplace"]
# physical ranges (same as data.FACTOR_RANGES)
RANGES = [(0.18, 0.38), (-0.45, 0.45), (-0.45, 0.45), (0.0, 0.8), (0.0, 0.45)]


def _laplace(shape, b, g):
    u = torch.rand(shape, generator=g) - 0.5
    return -b * torch.sign(u) * torch.log1p((-2 * u.abs()).clamp(min=-1 + 1e-7))


def _reflect(x, lo, hi):
    r = torch.remainder((x - lo) / (hi - lo), 2.0)
    r = torch.where(r > 1, 2 - r, r)
    return lo + r * (hi - lo)


def cdf(x, kind):
    if kind == "uniform":
        lo, hi = -SQRT3, SQRT3
        return (x - lo) / (hi - lo)
    return torch.where(x < 0, 0.5 * torch.exp(x / B_LAP), 1 - 0.5 * torch.exp(-x / B_LAP))


def inv_cdf(u, kind):
    u = u.clamp(1e-6, 1 - 1e-6)
    if kind == "uniform":
        return u * 2 * SQRT3 - SQRT3
    return torch.where(u < 0.5, B_LAP * torch.log(2 * u), -B_LAP * torch.log(2 * (1 - u)))


def sample_mixed_factors(n, g):
    """Latents in unit-variance space per kind; returns (latents [n,5], physical [n,5], shape [n])."""
    cols, phys = [], []
    for i, kind in enumerate(KINDS):
        if kind == "uniform":
            s = (torch.rand(n, generator=g) * 2 - 1) * SQRT3
        else:
            s = _laplace((n,), B_LAP, g)
        cols.append(s)
        lo, hi = RANGES[i]
        phys.append(lo + cdf(s, kind) * (hi - lo))
    lat = torch.stack(cols, 1)
    return lat, torch.stack(phys, 1), torch.randint(0, NUM_SHAPE_CLASSES, (n,), generator=g)


def jitter_mixed(lat, g, step=0.05):
    """Stationary jitter in CDF space; returns (lat2, phys2, delta_in_range_units)."""
    d = _laplace(lat.shape, step, g)
    cols, phys = [], []
    for i, kind in enumerate(KINDS):
        u2 = _reflect(cdf(lat[:, i], kind) + d[:, i], 0.0, 1.0)
        s2 = inv_cdf(u2, kind)
        cols.append(s2)
        lo, hi = RANGES[i]
        phys.append(lo + u2 * (hi - lo))
    lat2 = torch.stack(cols, 1)
    phys2 = torch.stack(phys, 1)
    lo = torch.tensor([r[0] for r in RANGES]); hi = torch.tensor([r[1] for r in RANGES])
    delta = (phys2 - phys2)  # placeholder, computed by caller
    return lat2, phys2


def render_mixed(phys, shape, size=32):
    """Same geometry as data.render_shapes but from physical factors [n,5]."""
    n = phys.shape[0]
    scale, px, py, hue, bg = [phys[:, i] for i in range(5)]
    lin = torch.linspace(-1.0, 1.0, size, device=phys.device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    u = xx[None] - px[:, None, None]
    v = yy[None] - py[:, None, None]
    s = scale[:, None, None]
    circle = (u ** 2 + v ** 2) < s ** 2
    square = torch.maximum(u.abs(), v.abs()) < 0.85 * s
    tri = (v < 0.6 * s) & (v > -1.1 * s + 1.75 * u.abs())
    mask = torch.where(shape[:, None, None] == 0, circle,
                        torch.where(shape[:, None, None] == 1, square, tri)).float()
    color = _hsv_to_rgb(hue, torch.full_like(hue, 0.85), torch.full_like(hue, 0.95))
    img = mask[:, None] * color[:, :, None, None] + (1 - mask[:, None]) * bg[:, None, None, None].expand(n, 3, 1, 1)
    return img
