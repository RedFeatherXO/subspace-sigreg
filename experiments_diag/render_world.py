"""Render world: rendered 32x32 binary images of a rectangle with 5 controlled factors.

Factors: pos_x, pos_y, scale, hue (grayscale value), background (grayscale value).
Jittered versions: each factor shifts by a small Laplace step (reflected at borders).
Encoder: small CNN -> 5-dim embedding. Same losses as toy2 (all_uniform vs matched).
CPU-only. This bridges toy world (MLP mixing) and real shapes (renderer).
"""
import itertools
import math

import torch
import torch.nn as nn

from jepa_subspace.losses import epps_pulley, independence_reg, shuffle_independence_reg, sigreg
from jepa_subspace.toy2 import matched_axis_reg, best_perm, address_hits, kurtosis, cdf, inv_cdf
from jepa_subspace.toy import mcc, lin_r2, dep_from_others

# Render world uses the same mixed KINDS as toy2: 3 uniform + 2 laplace (scale, bg)
KINDS = ["uniform", "uniform", "laplace", "uniform", "laplace"]

SQRT3 = math.sqrt(3.0)
D_S = 5
IMG = 32


def laplace(shape, b, g):
    u = torch.rand(shape, generator=g) - 0.5
    return -b * torch.sign(u) * torch.log1p((-2 * u.abs()).clamp(min=-1 + 1e-6))


def reflect(x, lo, hi):
    r = torch.remainder((x - lo) / (hi - lo), 2.0)
    r = torch.where(r > 1, 2 - r, r)
    return lo + r * (hi - lo)


def sample_factors(n, g):
    """5 latents with KINDS distributions (3 uniform + 2 laplace), unit variance."""
    from jepa_subspace.toy2 import sample_latents as _sl
    # sample_latents uses toy2.KINDS (u,u,u,L,L); we want (u,u,L,u,L) for render world.
    # Build directly:
    B_LAP = 1.0 / math.sqrt(2.0)
    cols = []
    for kind in KINDS:
        if kind == "uniform":
            cols.append((torch.rand(n, generator=g) * 2 - 1) * SQRT3)
        else:
            cols.append(laplace((n,), B_LAP, g))
    return torch.stack(cols, 1)


def jitter_factors(s, g, step=0.05):
    """Stationary jitter via CDF trick per factor kind."""
    d = laplace((s.shape[0], D_S), step, g)
    cols = []
    for i, kind in enumerate(KINDS):
        u = cdf(s[:, i], kind)
        u2 = reflect(u + d[:, i], 0.0, 1.0)
        cols.append(inv_cdf(u2, kind))
    return torch.stack(cols, 1)


def render(s):
    """Render batch of 32x32 grayscale images from factors. s columns: pos_x, pos_y, scale, hue, bg.

    Each factor is mapped to [0,1] via its own CDF (uniform or laplace).
    """
    n = s.shape[0]
    u = torch.stack([cdf(s[:, i], KINDS[i]) for i in range(D_S)], 1).clamp(0, 1)
    img = torch.zeros(n, 1, IMG, IMG)
    bg = u[:, 4:5, None, None]
    img[:] = bg * 0.5  # background gray level 0..0.5
    cx = (u[:, 0] * (IMG - 1)).round().long()
    cy = (u[:, 1] * (IMG - 1)).round().long()
    half = (u[:, 2] * 6 + 2).round().long().clamp(2, 8)  # half-size 2..8
    val = 0.5 + u[:, 3] * 0.5  # rectangle gray 0.5..1.0
    for i in range(n):
        x0 = max(0, cx[i] - half[i]); x1 = min(IMG, cx[i] + half[i] + 1)
        y0 = max(0, cy[i] - half[i]); y1 = min(IMG, cy[i] + half[i] + 1)
        img[i, 0, y0:y1, x0:x1] = val[i]
    return img


class ConvEnc(nn.Module):
    def __init__(self, d_z=D_S):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, d_z),
        )

    def forward(self, x):
        return self.net(x)


def rule(z, cond):
    indep = independence_reg(z) + shuffle_independence_reg(z)
    if cond == "all_gauss":
        return sigreg(z, 64)
    if cond == "all_uniform":
        return epps_pulley(z, "uniform") + indep
    if cond == "matched":
        return matched_axis_reg(z, KINDS) + indep
    raise ValueError(cond)


def run_render(cond, seed, steps=1500, batch=128, lam=0.05, jitter=0.05, noise=0.02, device="cpu"):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = ConvEnc().to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    diverged = False
    for step in range(steps):
        s = sample_factors(batch, g)
        s2 = jitter_factors(s, g, step=jitter)
        x1 = render(s) + noise * torch.randn(batch, 1, IMG, IMG, generator=g)
        x2 = render(s2) + noise * torch.randn(batch, 1, IMG, IMG, generator=g)
        z1, z2 = enc(x1), enc(x2)
        pred = ((z1 - z2) ** 2).mean()
        reg = (rule(z1, cond) + rule(z2, cond)) / 2
        loss = (1 - lam) * pred + lam * reg
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()

    with torch.no_grad():
        s_eval = sample_factors(2000, torch.Generator().manual_seed(999))
        z = enc(render(s_eval))
    if diverged or not torch.isfinite(z).all():
        return {"cond": cond, "seed": seed, "lin_r2": float("nan"), "mcc": float("nan"),
                "dep_others": float("nan"), "diverged": True}
    perm = best_perm(z, s_eval)
    k = kurtosis(z).tolist()
    return {"cond": cond, "seed": seed, "jitter": jitter, "lam": lam,
            "lin_r2": lin_r2(z, s_eval), "mcc": mcc(z, s_eval),
            "dep_others": dep_from_others(z.detach()),
            "perm": list(perm), "address_hits": address_hits(perm),
            "kurtosis": k, "diverged": False}


if __name__ == "__main__":
    import json
    rows = []
    for cond in ("all_uniform", "matched"):
        for seed in range(3):
            r = run_render(cond, seed)
            rows.append(r)
            print(f"{cond:12s} s{seed}  linR2 {r['lin_r2']:.3f}  MCC {r['mcc']:.3f}  "
                  f"dep {r['dep_others']:.3f}  addr {r['address_hits']:.2f}  "
                  f"kurt " + " ".join(f"{x:+.2f}" for x in r["kurtosis"]), flush=True)
    json.dump(rows, open("experiments_diag/render_results.json", "w"), indent=2)
