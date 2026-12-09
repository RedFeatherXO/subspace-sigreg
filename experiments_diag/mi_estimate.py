"""Estimate I(s; x) between latents and observations (MINE bound), for MLP-mixer and render worlds.

CPU-only. n kept small (5000) to avoid OOM; MINE is the primary estimator (kNN dropped —
reviewer showed the joint-vs-marginal space mismatch makes it unreliable).
"""
import math

import torch
import torch.nn as nn

from jepa_subspace.toy2 import sample_latents
from experiments_diag.toy2_ext import MixerX


def mine_bound(s, x, hidden=128, epochs=400, lr=1e-3, batch=1024):
    """MINE (DV) lower bound on I(s;x) in nats, chunked over batches."""
    n = s.shape[0]
    d_s, d_x = s.shape[1], x.shape[1]
    net = nn.Sequential(nn.Linear(d_s + d_x, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ema = None
    g = torch.Generator().manual_seed(42)
    for ep in range(epochs):
        idx = torch.randperm(n, generator=g)[:batch]
        s1, x1 = s[idx], x[idx]
        s2 = s[torch.randperm(n, generator=g)[:batch]]
        t_joint = net(torch.cat([s1, x1], 1)).mean()
        t_marg = net(torch.cat([s2, x1], 1))
        m = t_marg.mean().detach()
        ema = m if ema is None else 0.9 * ema + 0.1 * m
        mi = t_joint - (torch.log(torch.exp(t_marg - ema).mean() + 1e-8) + ema)
        opt.zero_grad()
        (-mi).backward()
        opt.step()
    with torch.no_grad():
        idx = torch.randperm(n, generator=g)[: n // 2]
        mi = (net(torch.cat([s[idx], x[idx]], 1)).mean()
              - net(torch.cat([s[torch.randperm(n, generator=g)[:len(idx)]], x[idx]], 1)).logsumexp(0)
              + math.log(len(idx)))
    return mi.item()


def estimate_mlp(noise=0.02, strength=1.5, d_x=20, n=5000, seed=0):
    g = torch.Generator().manual_seed(seed)
    mixer = MixerX(torch.Generator().manual_seed(1000 + seed), strength=strength, d_x=d_x)
    s = sample_latents(n, g)
    x = mixer(s) + noise * torch.randn(n, d_x, generator=g)
    mi = mine_bound(s, x)
    return {"world": "mlp", "noise": noise, "strength": strength, "d_x": d_x,
            "mi_nats": mi, "mi_bits_total": mi / math.log(2),
            "mi_bits_per_latent": mi / math.log(2) / s.shape[1]}


def estimate_render(noise=0.02, jitter=0.05, n=5000, seed=0):
    from experiments_diag.render_world import sample_factors, render
    g = torch.Generator().manual_seed(seed)
    s = sample_factors(n, g)
    x = render(s).flatten(1) + noise * torch.randn(n, 32 * 32, generator=g)
    mi = mine_bound(s, x, hidden=256, epochs=300)
    return {"world": "render", "noise": noise, "jitter": jitter,
            "mi_nats": mi, "mi_bits_total": mi / math.log(2),
            "mi_bits_per_latent": mi / math.log(2) / s.shape[1]}


if __name__ == "__main__":
    import json
    torch.set_num_threads(4)
    rows = []
    for noise in (0.02, 0.1, 0.3):
        r = estimate_mlp(noise=noise)
        rows.append(r)
        print(f"mlp   noise={r['noise']:.2f}  I(s;x) = {r['mi_bits_total']:.2f} bits total, {r['mi_bits_per_latent']:.3f} bits/latent", flush=True)
    for noise in (0.02, 0.1):
        r = estimate_render(noise=noise)
        rows.append(r)
        print(f"render noise={r['noise']:.2f}  I(s;x) = {r['mi_bits_total']:.2f} bits total, {r['mi_bits_per_latent']:.3f} bits/latent", flush=True)
    json.dump(rows, open("experiments_diag/mi_results.json", "w"), indent=2)
