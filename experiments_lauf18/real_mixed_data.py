"""World B for lauf18 v3 (CLOUD C-003 v3): scale/bg truncated Laplace in the IMAGE (phys),
pos_x/pos_y/hue uniform. mixed_data.py untouched. CDF/Inv-CDF per PREREG Fassung 3.
"""
import math

import torch

from experiments_lauf6.mixed_data import RANGES, KINDS, sample_mixed_factors

B_REL = 0.1  # laplace scale b = 0.1 * (hi-lo) per factor


def _laplace_params(i):
    lo, hi = RANGES[i]
    mu = (lo + hi) / 2
    b = B_REL * (hi - lo)
    return lo, hi, mu, b


def cdf_phys(x, i):
    """Truncated Laplace CDF on [lo,hi], factor i. x: tensor of phys values."""
    lo, hi, mu, b = _laplace_params(i)
    F = torch.where(x < mu, 0.5 * torch.exp((x - mu) / b), 1 - 0.5 * torch.exp(-(x - mu) / b))
    Flo = 0.5 * math.exp((lo - mu) / b)
    Fhi = 1 - 0.5 * math.exp(-(hi - mu) / b)
    return (F - Flo) / (Fhi - Flo)


def inv_cdf_phys(v, i):
    """Inverse truncated Laplace CDF. v in [0,1]."""
    lo, hi, mu, b = _laplace_params(i)
    Flo = 0.5 * math.exp((lo - mu) / b)
    Fhi = 1 - 0.5 * math.exp(-(hi - mu) / b)
    F = Flo + v * (Fhi - Flo)
    return torch.where(F < 0.5, mu + b * torch.log(2 * F.clamp(min=1e-12)),
                       mu - b * torch.log(2 * (1 - F).clamp(min=1e-12)))


def sample_real_mixed(n, g):
    """lat/phys/shape like sample_mixed_factors, but phys from truncated Laplace for
    laplace-kind factors (scale idx0, bg idx4), uniform for the rest."""
    lat, phys, shape = sample_mixed_factors(n, g)
    u = torch.rand(n, 5, generator=g)
    for i, kind in enumerate(KINDS):
        if kind == "laplace":
            lo, hi = RANGES[i]
            phys[:, i] = inv_cdf_phys(u[:, i], i).clamp(lo, hi)
    return lat, phys, shape


def jitter_real_mixed(phys, g, step=0.05):
    """Jitter in CDF space with reflection on [0,1] (keeps truncated distribution stationary)."""
    n = phys.shape[0]
    phys2 = phys.clone()
    for i, kind in enumerate(KINDS):
        lo, hi = RANGES[i]
        if kind == "laplace":
            v = cdf_phys(phys[:, i], i)
            lap = -step * torch.sign(torch.rand(n, generator=g) - 0.5) * torch.log(
                1 - 2 * (torch.rand(n, generator=g) - 0.5).abs() + 1e-9)
            v2 = v + lap
            v2 = torch.where(v2 < 0, -v2, torch.where(v2 > 1, 2 - v2, v2))  # reflect
            phys2[:, i] = inv_cdf_phys(v2.clamp(0, 1), i)
        else:
            phys2[:, i] = (phys[:, i] + step * (torch.rand(n, generator=g) * 2 - 1)).clamp(lo, hi)
    return phys, phys2
