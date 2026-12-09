"""Delta-prediction in the toy world (CPU): does giving the predictor the known factor change
delta = s' - s force the factors (esp. position-like latents) into z?

Reuses toy2_ext world + losses + metrics. Conditions:
  no_delta   : plain prediction z1 ~ z2 (as before)
  delta      : z2_hat = P(z1, delta), loss ||z2_hat - z2||^2
  delta_unif : delta-prediction + uniform rule on z
"""
import math

import torch
import torch.nn as nn

from jepa_subspace.toy2 import sample_pairs, sample_latents, kurtosis, best_perm, address_hits
from jepa_subspace.toy import mcc, lin_r2, dep_from_others
from jepa_subspace.losses import epps_pulley, independence_reg, shuffle_independence_reg
from experiments_diag.toy2_ext import MixerX, matched_axis_reg
from jepa_subspace.toy2 import KINDS

D_S = 5


def run_delta_toy(cond, seed, steps=2500, batch=512, lam=0.05, noise=0.02, strength=1.5, d_x=20):
    """cond in {no_delta, delta, delta_unif, delta_matched}."""
    torch.set_num_threads(4)
    gw = torch.Generator().manual_seed(1000 + seed)
    mixer = MixerX(gw, strength=strength, d_x=d_x)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = nn.Sequential(nn.Linear(d_x, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S))
    pred = nn.Sequential(nn.Linear(D_S + D_S, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S))
    params = list(enc.parameters()) + (list(pred.parameters()) if cond != "no_delta" else [])
    opt = torch.optim.Adam(params, lr=1e-3)
    diverged = False
    for step in range(steps):
        s, s2 = sample_pairs(batch, g)
        delta = (s2 - s) / (s.std(0, keepdim=True) + 1e-6)  # standardized factor change
        x1 = mixer(s) + noise * torch.randn(batch, d_x, generator=g)
        x2 = mixer(s2) + noise * torch.randn(batch, d_x, generator=g)
        z1, z2 = enc(x1), enc(x2)
        if cond == "no_delta":
            ploss = ((z1 - z2) ** 2).mean()
        else:
            z2_hat = pred(torch.cat([z1, delta], 1))
            ploss = ((z2_hat - z2) ** 2).mean()
        reg = 0.0
        if cond in ("delta_unif",):
            reg = epps_pulley(z1, "uniform") + independence_reg(z1) + shuffle_independence_reg(z1)
        elif cond in ("delta_matched",):
            reg = matched_axis_reg(z1, KINDS) + independence_reg(z1) + shuffle_independence_reg(z1)
        loss = (1 - lam) * ploss + lam * reg
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    with torch.no_grad():
        s_eval = sample_latents(4000, torch.Generator().manual_seed(999))
        z = enc(mixer(s_eval))
    if diverged or not torch.isfinite(z).all():
        return {"cond": cond, "seed": seed, "mcc": float("nan"), "diverged": True}
    perm = best_perm(z, s_eval)
    k = kurtosis(z).tolist()
    return {"cond": cond, "seed": seed, "lam": lam, "noise": noise,
            "lin_r2": lin_r2(z, s_eval), "mcc": mcc(z, s_eval),
            "dep_others": dep_from_others(z.detach()),
            "perm": list(perm), "address_hits": address_hits(perm),
            "kurtosis": k, "diverged": False}


if __name__ == "__main__":
    import json
    rows = []
    for cond in ("no_delta", "delta", "delta_unif", "delta_matched"):
        for seed in range(5):
            r = run_delta_toy(cond, seed)
            r["seconds"] = 0
            rows.append(r)
            print(f"{cond:14s} s{seed}  linR2 {r['lin_r2']:.3f}  MCC {r['mcc']:.3f}  "
                  f"addr {r['address_hits']:.2f}  dep {r['dep_others']:.3f}", flush=True)
    json.dump(rows, open("experiments_lauf4/delta_toy_results.json", "w"), indent=2)
