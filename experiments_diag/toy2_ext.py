"""Extended toy world 2: scale lambda / noise / strength / d_x; oracle; harder rules. CPU-only.

Reuses world + metrics from jepa_subspace.toy2, losses from jepa_subspace.losses.
World: 5 latents (s1-s3 uniform, s4-s5 laplace), mixed via fixed random net into d_x dims.
"""
import itertools
import math

import torch
import torch.nn as nn

from jepa_subspace.losses import (
    sigreg,
    epps_pulley,
    independence_reg,
    shuffle_independence_reg,
)
from jepa_subspace.toy2 import (
    KINDS,
    D_S,
    sample_latents,
    sample_pairs,
    kurtosis,
    best_perm,
    address_hits,
    matched_axis_reg,
    negentropy,
)
from jepa_subspace.toy import mcc, lin_r2, dep_from_others

SQRT3 = math.sqrt(3.0)


class MixerX(nn.Module):
    """Flexible-dims version of toy.Mixer: R^5 -> R^d_x, strength>1 bends with sin/tanh."""

    def __init__(self, g, strength=1.5, d_x=20):
        super().__init__()
        self.strength = strength
        self.l1 = nn.Linear(D_S, d_x)
        self.l2 = nn.Linear(d_x, d_x)
        self.l3 = nn.Linear(d_x, d_x)
        for l in (self.l1, self.l2, self.l3):
            nn.init.orthogonal_(l.weight, generator=g)
            nn.init.normal_(l.bias, std=0.1, generator=g)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, s):
        if self.strength > 1:
            a = torch.sin(self.strength * self.l1(s))
            a = torch.tanh(self.strength * self.l2(a))
            return self.l3(a)
        a = nn.functional.leaky_relu(self.l1(s), 0.2)
        a = nn.functional.leaky_relu(self.l2(a), 0.2)
        return self.l3(a)


def moment_match(z, kinds):
    """Harder per-axis rule: match excess kurtosis target (uniform -1.2, gauss 0, laplace +3)."""
    k = kurtosis(z)
    target = {"uniform": -1.2, "gaussian": 0.0, "laplace": 3.0}
    return sum((k[i] - target[kinds[i]]) ** 2 for i in range(len(kinds))) / len(kinds)


def _theoretical_quantiles(kind, n, device):
    """Quantiles of the unit-variance target distribution at n equally spaced probabilities."""
    p = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    if kind == "uniform":
        return p * 2 * SQRT3 - SQRT3
    if kind == "gaussian":
        return torch.special.ndtri(p)
    if kind == "laplace":
        b = 1.0 / math.sqrt(2.0)
        return torch.where(p < 0.5, b * torch.log(2 * p), -b * torch.log(2 * (1 - p)))
    raise ValueError(kind)


def quantile_match(z, kinds, n_q=64):
    """Q-Q style rule (VISReg-like): compare sorted column values with theoretical quantiles.

    Sees tails (unlike Epps-Pulley which weights the center). Per-axis MSE in quantile space.
    """
    n = z.shape[0]
    zs = torch.sort(z, dim=0).values
    loss = 0.0
    for j, kind in enumerate(kinds):
        q_theo = _theoretical_quantiles(kind, n, z.device)
        # compare at n_q evenly spaced positions
        idx = torch.linspace(0, n - 1, n_q, device=z.device).round().long()
        loss = loss + ((zs[idx, j] - q_theo[idx]) ** 2).mean()
    return loss / len(kinds)


def oracle_loss(z, s):
    """Supervised axis<->factor matching: maximize |corr| of axis i with factor i."""
    zc = (z - z.mean(0)) / (z.std(0) + 1e-6)
    sc = (s - s.mean(0)) / (s.std(0) + 1e-6)
    c = (zc.T @ sc / z.shape[0]).abs()
    return -sum(c[i, i] for i in range(D_S)) / D_S


def rule_ext(z, cond, gamma=1.0, use_moment=False, use_oracle=False, s=None):
    indep = independence_reg(z) + shuffle_independence_reg(z)
    if cond == "all_gauss":
        return sigreg(z, 128)
    if cond == "all_uniform":
        return epps_pulley(z, "uniform") + indep
    if cond in ("matched", "matched_moment", "matched_oracle", "matched_quantile"):
        if use_moment or cond == "matched_moment":
            r = moment_match(z, KINDS)
        elif cond == "matched_quantile":
            r = quantile_match(z, KINDS)
        else:
            r = matched_axis_reg(z, KINDS)
        r = r + indep
        if use_oracle or cond == "matched_oracle":
            r = r + 0.5 * oracle_loss(z, s)
        return r
    if cond == "learned_nongauss":
        moments = (z.mean(0) ** 2 + (z.var(0) - 1) ** 2).mean()
        return moments + indep - gamma * negentropy(z).sum()
    if cond == "no_reg":
        return z.sum() * 0.0  # zero rule; only used with lam=0
    raise ValueError(cond)


def run_one(cond, seed, steps=2500, batch=512, lam=0.05, noise=0.02,
            strength=1.5, d_x=20, gamma=1.0, device="cpu"):
    torch.set_num_threads(4)
    gw = torch.Generator().manual_seed(1000 + seed)
    mixer = MixerX(gw, strength=strength, d_x=d_x).to(device)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = nn.Sequential(
        nn.Linear(d_x, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S)
    ).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    diverged = False
    for step in range(steps):
        s, s2 = sample_pairs(batch, g)
        x1 = mixer(s) + noise * torch.randn(batch, d_x, generator=g)
        x2 = mixer(s2) + noise * torch.randn(batch, d_x, generator=g)
        z1, z2 = enc(x1), enc(x2)
        pred = ((z1 - z2) ** 2).mean()
        reg = (rule_ext(z1, cond, gamma, s=s) + rule_ext(z2, cond, gamma, s=s2)) / 2
        loss = (1 - lam) * pred + lam * reg
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()

    with torch.no_grad():
        s_eval = sample_latents(4000, torch.Generator().manual_seed(999))
        z = enc(mixer(s_eval))
    if diverged or not torch.isfinite(z).all():
        return {"cond": cond, "seed": seed, "lam": lam, "noise": noise, "strength": strength,
                "d_x": d_x, "lin_r2": float("nan"), "mcc": float("nan"), "dep_others": float("nan"),
                "address_hits": float("nan"), "kurtosis": [float("nan")] * D_S, "diverged": True}
    perm = best_perm(z, s_eval)
    k = kurtosis(z).tolist()
    return {
        "cond": cond, "seed": seed, "lam": lam, "noise": noise, "strength": strength, "d_x": d_x,
        "lin_r2": lin_r2(z, s_eval), "mcc": mcc(z, s_eval), "dep_others": dep_from_others(z.detach()),
        "perm_axis_to_latent": list(perm), "address_hits": address_hits(perm),
        "kurtosis": k, "kurt_axes_1_3": sum(k[:3]) / 3, "kurt_axes_4_5": sum(k[3:]) / 2,
        "diverged": False,
    }
