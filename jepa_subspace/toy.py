"""Toy world with known latents: does the loss recover individual factors?

World: 5 independent latents s (uniform or gaussian, unit variance), observed through a fixed
random nonlinear mixing x = g(s) in 20 dims. Positive pairs are either
  - static:  same s, only observation noise (like runs 1 and 2), or
  - jitter:  s' = s + small Laplace step per latent (reflected at the borders for uniform,
             Ornstein-Uhlenbeck-like shrinkage for gaussian, so the world stays stationary).
An MLP encoder maps x to z (5 dims) and is trained with prediction loss + a distribution rule.

Metrics: linear R2 (z -> s), MCC (mean |corr| after best one-to-one matching of axes to latents),
and how well each z axis is predicted from the other axes (folding check).

Usage: python -m jepa_subspace.toy --seeds 5 --steps 3000
"""
import argparse
import itertools
import json
import math
import time

import torch
import torch.nn as nn

from .losses import sigreg, axis_reg, independence_reg, shuffle_independence_reg

SQRT3 = math.sqrt(3.0)
D_S, D_X = 5, 20

CONDS = {
    # name: (world, pairs, rule)
    "static_uniform": ("uniform", "static", "uniform"),
    "jitter_gauss": ("uniform", "jitter", "gaussian"),
    "jitter_uniform": ("uniform", "jitter", "uniform"),
    "gworld_gauss": ("gaussian", "jitter", "gaussian"),
    "gworld_uniform": ("gaussian", "jitter", "uniform"),
}


def laplace(shape, b, g):
    u = torch.rand(shape, generator=g) - 0.5
    return -b * torch.sign(u) * torch.log1p((-2 * u.abs()).clamp(min=-1 + 1e-6))


def reflect(x, lo, hi):
    r = torch.remainder((x - lo) / (hi - lo), 2.0)
    r = torch.where(r > 1, 2 - r, r)
    return lo + r * (hi - lo)


def sample_pairs(n, world, pairs, g, step=0.15, noise=0.02):
    if world == "uniform":
        s = (torch.rand(n, D_S, generator=g) * 2 - 1) * SQRT3
    else:
        s = torch.randn(n, D_S, generator=g)
    if pairs == "static":
        return s, s.clone()
    d = laplace((n, D_S), step, g)
    if world == "uniform":
        s2 = reflect(s + d, -SQRT3, SQRT3)
    else:  # stationary: shrink a little and add matching noise variance
        r = 0.98
        s2 = r * s + math.sqrt(1 - r ** 2) * d / (step * math.sqrt(2))
    return s, s2


class Mixer(nn.Module):
    """Fixed random nonlinear map R^5 -> R^20. strength>1 makes it bend more (closer to rendering)."""

    def __init__(self, g, strength=1.0):
        super().__init__()
        self.strength = strength
        self.l1 = nn.Linear(D_S, D_X)
        self.l2 = nn.Linear(D_X, D_X)
        self.l3 = nn.Linear(D_X, D_X)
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


def mcc(z, s):
    zc = (z - z.mean(0)) / (z.std(0) + 1e-6)
    sc = (s - s.mean(0)) / (s.std(0) + 1e-6)
    c = (zc.T @ sc / z.shape[0]).abs()
    best = max(sum(c[i, p[i]] for i in range(D_S)) for p in itertools.permutations(range(D_S)))
    return (best / D_S).item()


def lin_r2(z, s):
    x = torch.cat([z, torch.ones(z.shape[0], 1)], 1)
    w = torch.linalg.lstsq(x, s).solution
    res = ((s - x @ w) ** 2).sum(0)
    tot = ((s - s.mean(0)) ** 2).sum(0)
    return (1 - res / tot).mean().item()


def dep_from_others(z, epochs=300):
    """Mean R2 of predicting each z axis from the remaining axes with a small MLP (folding check)."""
    out = []
    n = z.shape[0] // 2
    for i in range(z.shape[1]):
        x = torch.cat([z[:, :i], z[:, i + 1:]], 1)
        y = z[:, i:i + 1]
        net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(epochs):
            loss = ((net(x[:n]) - y[:n]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = net(x[n:])
            out.append(1 - (((pred - y[n:]) ** 2).sum() / ((y[n:] - y[n:].mean()) ** 2).sum()).item())
    return sum(out) / len(out)


def run(cond, seed, steps, batch=512, lam=0.05, strength=1.0):
    world, pairs, rule = CONDS[cond]
    gw = torch.Generator().manual_seed(1000 + seed)
    mixer = Mixer(gw, strength)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = nn.Sequential(nn.Linear(D_X, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    for step in range(steps):
        s, s2 = sample_pairs(batch, world, pairs, g)
        x1 = mixer(s) + 0.02 * torch.randn(batch, D_X, generator=g)
        x2 = mixer(s2) + 0.02 * torch.randn(batch, D_X, generator=g)
        z1, z2 = enc(x1), enc(x2)
        pred = ((z1 - z2) ** 2).mean()
        reg = 0.0
        for z in (z1, z2):
            if rule == "gaussian" and cond in ("jitter_gauss", "gworld_gauss"):
                reg = reg + sigreg(z, 128)
            else:
                reg = reg + axis_reg(z, rule) + independence_reg(z) + shuffle_independence_reg(z)
        loss = (1 - lam) * pred + lam * reg / 2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        s, _ = sample_pairs(4000, world, "static", torch.Generator().manual_seed(999))
        z = enc(mixer(s))
    if not torch.isfinite(z).all():
        return {"cond": cond, "seed": seed, "lin_r2": float("nan"), "mcc": float("nan"),
                "dep_others": float("nan"), "diverged": True}
    return {"cond": cond, "seed": seed, "lin_r2": lin_r2(z, s), "mcc": mcc(z, s),
            "dep_others": dep_from_others(z.detach())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-list", nargs="*", type=int, default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default="toy_results.json")
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    ap.add_argument("--strength", type=float, default=1.0, help=">1: strongly bending sin/tanh mixing")
    args = ap.parse_args()
    rows = []
    for cond in args.conds:
        for seed in (args.seed_list if args.seed_list is not None else range(args.seeds)):
            t = time.time()
            r = run(cond, seed, args.steps, strength=args.strength)
            rows.append(r)
            print(f"{cond:16s} s{seed}  linR2 {r['lin_r2']:.3f}  MCC {r['mcc']:.3f}  "
                  f"dep {r['dep_others']:.3f}  ({time.time() - t:.0f}s)", flush=True)
    json.dump(rows, open(args.out, "w"), indent=2)
    print("\nmean over seeds:")
    for cond in args.conds:
        rs = [r for r in rows if r["cond"] == cond]
        m = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        print(f"{cond:16s} linR2 {m('lin_r2'):.3f}  MCC {m('mcc'):.3f}  dep {m('dep_others'):.3f}")


if __name__ == "__main__":
    main()
