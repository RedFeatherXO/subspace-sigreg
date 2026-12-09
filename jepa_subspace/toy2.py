"""Toy world 2: mixed latent distributions (3 uniform + 2 Laplace).

Questions:
  1. Does a matched per-axis target shape (uniform, uniform, uniform, laplace, laplace) help?
  2. Does the target shape act as an "address", i.e. do the Laplace latents land on axes 4-5?
  3. Can the encoder learn the shapes itself when only "not Gaussian" is asked (FastICA-like)?

World: 5 independent unit-variance latents. s1-s3 ~ U(-sqrt3, sqrt3), s4-s5 ~ Laplace(b=1/sqrt2).
Jittered pairs are stationary: u = F(s), u' = reflect(u + Laplace step, 0, 1), s' = F^-1(u').
Observation x = Mixer(s) + 0.02 * noise (strongly bending mixer, strength 1.5). CPU only.

Usage:
  python -m jepa_subspace.toy2 --check-stationary
  python -m jepa_subspace.toy2 --seeds 1 --steps 300 --out toy2_smoke.json
  python -m jepa_subspace.toy2 --conds learned_nongauss --seed-list 0 --gammas 1 10 100
  python -m jepa_subspace.toy2 --seeds 5 --steps 2500 --gamma <best> --out toy2_results.json
"""
import argparse
import itertools
import json
import math
import time

import torch
import torch.nn as nn

from .toy import Mixer, mcc, lin_r2, dep_from_others, reflect, laplace
from .losses import sigreg, epps_pulley, independence_reg, shuffle_independence_reg

SQRT3 = math.sqrt(3.0)
B_LAP = 1.0 / math.sqrt(2.0)
D_S, D_X = 5, 20
KINDS = ["uniform", "uniform", "uniform", "laplace", "laplace"]
U_STEP = 0.04
LOGCOSH_GAUSS = 0.3746  # E[log cosh(y)] for y ~ N(0, 1)
EPS_U = 1e-6

CONDS = ["all_gauss", "all_uniform", "matched", "learned_nongauss"]


# ---------------------------------------------------------------- world
def cdf(s, kind):
    if kind == "uniform":
        return (s + SQRT3) / (2 * SQRT3)
    return torch.where(s < 0, 0.5 * torch.exp(s / B_LAP), 1 - 0.5 * torch.exp(-s / B_LAP))


def inv_cdf(u, kind):
    u = u.clamp(EPS_U, 1 - EPS_U)
    if kind == "uniform":
        return u * 2 * SQRT3 - SQRT3
    return torch.where(u < 0.5, B_LAP * torch.log(2 * u), -B_LAP * torch.log(2 * (1 - u)))


def sample_latents(n, g):
    cols = []
    for kind in KINDS:
        if kind == "uniform":
            cols.append((torch.rand(n, generator=g) * 2 - 1) * SQRT3)
        else:
            cols.append(laplace((n,), B_LAP, g))
    return torch.stack(cols, 1)


def sample_pairs(n, g):
    s = sample_latents(n, g)
    d = laplace((n, D_S), U_STEP, g)
    cols = []
    for i, kind in enumerate(KINDS):
        u = cdf(s[:, i], kind)
        u2 = reflect(u + d[:, i], 0.0, 1.0)
        cols.append(inv_cdf(u2, kind))
    return s, torch.stack(cols, 1)


def kurtosis(z):
    """Excess kurtosis per column (uniform -1.2, Gaussian 0, Laplace +3)."""
    zc = z - z.mean(0)
    v = (zc ** 2).mean(0)
    return (zc ** 4).mean(0) / v ** 2 - 3


def check_stationary(n=100_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    s, s2 = sample_pairs(n, g)
    v1, v2 = s.var(0), s2.var(0)
    k1, k2 = kurtosis(s), kurtosis(s2)
    ok = True
    print("latent  kind      var(s)  var(s')  kurt(s)  kurt(s')  mean|s'-s|")
    for i, kind in enumerate(KINDS):
        dv = abs(v2[i] / v1[i] - 1)
        dk = abs(k2[i] / k1[i] - 1)
        good = dv < 0.05 and dk < 0.05
        ok &= bool(good)
        print(f"s{i + 1}      {kind:8s}  {v1[i]:.3f}   {v2[i]:.3f}    {k1[i]:+.3f}   {k2[i]:+.3f}    "
              f"{(s2[:, i] - s[:, i]).abs().mean():.3f}  {'ok' if good else 'FAIL'}")
    print("stationary:", "OK" if ok else "FAILED")
    return ok


# ---------------------------------------------------------------- rules
def matched_axis_reg(z, kinds):
    """Per-column Epps-Pulley test, each column against its own target distribution."""
    return sum(epps_pulley(z[:, i:i + 1], k) for i, k in enumerate(kinds)) / len(kinds)


def negentropy(z, eps=1e-5):
    """FastICA log-cosh approximation per axis on standardised axes: (E log cosh y - 0.3746)^2."""
    y = (z - z.mean(0)) / (z.std(0) + eps)
    return (torch.log(torch.cosh(y)).mean(0) - LOGCOSH_GAUSS) ** 2


def rule(z, cond, gamma):
    if cond == "all_gauss":
        return sigreg(z, 128)
    indep = independence_reg(z) + shuffle_independence_reg(z)
    if cond == "all_uniform":
        return epps_pulley(z, "uniform") + indep
    if cond == "matched":
        return matched_axis_reg(z, KINDS) + indep
    if cond == "learned_nongauss":
        moments = (z.mean(0) ** 2 + (z.var(0) - 1) ** 2).mean()
        return moments + indep - gamma * negentropy(z).sum()
    raise ValueError(cond)


# ---------------------------------------------------------------- metrics
def best_perm(z, s):
    """Axis -> latent assignment maximising mean |corr| (same matching as toy.mcc)."""
    zc = (z - z.mean(0)) / (z.std(0) + 1e-6)
    sc = (s - s.mean(0)) / (s.std(0) + 1e-6)
    c = (zc.T @ sc / z.shape[0]).abs()
    return max(itertools.permutations(range(D_S)), key=lambda p: sum(c[i, p[i]].item() for i in range(D_S)))


def address_hits(perm):
    """Share of the Laplace latents (s4, s5) that are matched to axes 4-5. Chance = 0.4."""
    axis_of = {lat: ax for ax, lat in enumerate(perm)}
    return sum(axis_of[lat] in (3, 4) for lat in (3, 4)) / 2


# ---------------------------------------------------------------- training
def run(cond, seed, steps, gamma=10.0, batch=512, lam=0.05, strength=1.5):
    gw = torch.Generator().manual_seed(1000 + seed)
    mixer = Mixer(gw, strength)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = nn.Sequential(nn.Linear(D_X, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    nan_seen = False
    for step in range(steps):
        s, s2 = sample_pairs(batch, g)
        x1 = mixer(s) + 0.02 * torch.randn(batch, D_X, generator=g)
        x2 = mixer(s2) + 0.02 * torch.randn(batch, D_X, generator=g)
        z1, z2 = enc(x1), enc(x2)
        pred = ((z1 - z2) ** 2).mean()
        reg = (rule(z1, cond, gamma) + rule(z2, cond, gamma)) / 2
        loss = (1 - lam) * pred + lam * reg
        if not torch.isfinite(loss):
            nan_seen = True
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
    out = {"cond": cond, "seed": seed, "steps": steps, "gamma": gamma if cond == "learned_nongauss" else None}
    with torch.no_grad():
        s = sample_latents(4000, torch.Generator().manual_seed(999))
        z = enc(mixer(s))
    if nan_seen or not torch.isfinite(z).all():
        out.update({"lin_r2": float("nan"), "mcc": float("nan"), "dep_others": float("nan"),
                    "address_hits": float("nan"), "kurtosis": [float("nan")] * D_S, "diverged": True})
        return out
    perm = best_perm(z, s)
    k = kurtosis(z).tolist()
    out.update({"lin_r2": lin_r2(z, s), "mcc": mcc(z, s), "dep_others": dep_from_others(z.detach()),
                "perm_axis_to_latent": list(perm), "address_hits": address_hits(perm),
                "kurtosis": k, "kurt_axes_1_3": sum(k[:3]) / 3, "kurt_axes_4_5": sum(k[3:]) / 2,
                "final_pred": pred.item(), "final_reg": reg.item(), "diverged": False})
    return out


def fmt(r):
    return (f"{r['cond']:16s} s{r['seed']}" + (f" g{r['gamma']:g}" if r["gamma"] is not None else "") +
            f"  linR2 {r['lin_r2']:.3f}  MCC {r['mcc']:.3f}  dep {r['dep_others']:.3f}  "
            f"addr {r['address_hits']:.2f}  kurt " + " ".join(f"{x:+.2f}" for x in r["kurtosis"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-list", nargs="*", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--gamma", type=float, default=10.0, help="negentropy weight for learned_nongauss")
    ap.add_argument("--gammas", nargs="*", type=float, default=None, help="sweep gammas (learned_nongauss only)")
    ap.add_argument("--conds", nargs="*", default=CONDS)
    ap.add_argument("--out", default="toy2_results.json")
    ap.add_argument("--check-stationary", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.check_stationary:
        check_stationary()
        return
    seeds = args.seed_list if args.seed_list is not None else list(range(args.seeds))
    rows = []
    for cond in args.conds:
        gammas = args.gammas if (args.gammas and cond == "learned_nongauss") else [args.gamma]
        for gamma in gammas:
            for seed in seeds:
                t = time.time()
                r = run(cond, seed, args.steps, gamma=gamma)
                r["seconds"] = round(time.time() - t, 1)
                rows.append(r)
                print(fmt(r) + f"  ({r['seconds']:.0f}s)", flush=True)
                json.dump(rows, open(args.out, "w"), indent=2)
    print("\nmean +- std over seeds:")
    keys = ["lin_r2", "mcc", "dep_others", "address_hits", "kurt_axes_1_3", "kurt_axes_4_5"]
    groups = sorted({(r["cond"], r["gamma"]) for r in rows}, key=lambda c: (CONDS.index(c[0]), c[1] or 0))
    for cond, gamma in groups:
        rs = [r for r in rows if r["cond"] == cond and r["gamma"] == gamma and not r["diverged"]]
        if not rs:
            print(f"{cond:16s} all diverged")
            continue
        parts = []
        for k in keys:
            v = torch.tensor([r[k] for r in rs])
            sd = v.std().item() if len(rs) > 1 else 0.0
            parts.append(f"{k} {v.mean():.3f}+-{sd:.3f}")
        print(f"{cond:16s}" + (f" g{gamma:g}" if gamma is not None else "") + f" (n={len(rs)})  " + "  ".join(parts))


if __name__ == "__main__":
    main()
