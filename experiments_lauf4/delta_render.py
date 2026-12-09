"""Delta-prediction in the render world (CPU): same question as delta_toy but with real
32x32 rendered images and the ConvEnc encoder (reused from experiments_diag.render_world).

Conditions: no_delta / delta / delta_unif. Factors: pos_x, pos_y, scale, hue, bg (3 uniform + 2 laplace).
"""
import torch
import torch.nn as nn

from jepa_subspace.losses import epps_pulley, independence_reg, shuffle_independence_reg
from jepa_subspace.toy import mcc, lin_r2, dep_from_others
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits, matched_axis_reg, KINDS
from experiments_diag.render_world import ConvEnc, sample_factors, jitter_factors, render, IMG, D_S


def run_delta_render(cond, seed, steps=1500, batch=128, lam=0.05, jitter=0.05, noise=0.02):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    enc = ConvEnc()
    pred = nn.Sequential(nn.Linear(D_S + D_S, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D_S))
    params = list(enc.parameters()) + (list(pred.parameters()) if cond != "no_delta" else [])
    opt = torch.optim.Adam(params, lr=1e-3)
    diverged = False
    for step in range(steps):
        s = sample_factors(batch, g)
        s2 = jitter_factors(s, g, step=jitter)
        delta = (s2 - s) / (s.std(0, keepdim=True) + 1e-6)
        x1 = render(s) + noise * torch.randn(batch, 1, IMG, IMG, generator=g)
        x2 = render(s2) + noise * torch.randn(batch, 1, IMG, IMG, generator=g)
        z1, z2 = enc(x1), enc(x2)
        if cond == "no_delta":
            ploss = ((z1 - z2) ** 2).mean()
        else:
            z2_hat = pred(torch.cat([z1, delta], 1))
            ploss = ((z2_hat - z2) ** 2).mean()
        reg = 0.0
        if cond == "delta_unif":
            reg = epps_pulley(z1, "uniform") + independence_reg(z1) + shuffle_independence_reg(z1)
        loss = (1 - lam) * ploss + lam * reg
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    with torch.no_grad():
        s_eval = sample_factors(2000, torch.Generator().manual_seed(999))
        z = enc(render(s_eval))
    if diverged or not torch.isfinite(z).all():
        return {"cond": cond, "seed": seed, "mcc": float("nan"), "diverged": True}
    perm = best_perm(z, s_eval)
    return {"cond": cond, "seed": seed, "jitter": jitter, "lam": lam,
            "lin_r2": lin_r2(z, s_eval), "mcc": mcc(z, s_eval),
            "dep_others": dep_from_others(z.detach()),
            "perm": list(perm), "address_hits": address_hits(perm),
            "kurtosis": kurtosis(z).tolist(), "diverged": False}


if __name__ == "__main__":
    import json
    rows = []
    for cond in ("no_delta", "delta", "delta_unif"):
        for seed in range(3):
            r = run_delta_render(cond, seed)
            rows.append(r)
            print(f"{cond:12s} s{seed}  linR2 {r['lin_r2']:.3f}  MCC {r['mcc']:.3f}  "
                  f"addr {r['address_hits']:.2f}  dep {r['dep_others']:.3f}", flush=True)
    json.dump(rows, open("experiments_lauf4/delta_render_results.json", "w"), indent=2)
