"""Lauf 21 (Cloud): factor BLOCKS (subspaces) instead of single factor dims. Based on v20.py.
--block K: each of the 5 factors gets a block of K dims (fac_dim = 5*K). --head shared|linear.
Prior: every dim of block b gets the 1D target KINDS[b] (passend) or uniform (gleich), axis-aligned.
Independence is enforced only BETWEEN blocks (pairs inside a block may depend on each other).
With K=1 and --head shared this is identical to v20.py.
"""
"""Lauf 20 (Cloud): copy of experiments_lauf18/v18.py with ONE change: no separate linear fac head;
the 5 factor dims are the last 5 outputs of the shared nonlinear projector. Plus A_keine, all keine arms 5 seeds.
"""
"""Lauf 18 v3 (CLOUD C-003 v3, PREREG Fassung 3): Passen oder Mischen? ohne delta.
Worlds: A (mixed_data uniform images) / B (real_mixed_data truncated Laplace scale+bg in image).
Predictor gets zeros instead of delta. Conds: A_passend, A_gleich, B_passend, B_gleich (seeds 0-4),
B_keine (seeds 0-2). Seed-major. Metrics: mcc_rank (spearman vs phys, best perm), mcc_phys_pearson,
rank_per_factor, kurt_axes, h_mlp_r2_pos_y/x vs phys, phys_kurtosis, mcc_lat (world A), ckpt.pt.
Usage: python -u -m experiments_lauf18.v18 --steps 5600 --seeds 0 1 2 3 4 --conds A_passend ... --amp --out experiments_lauf18/results_v18
"""
import argparse
import itertools
import json
import math
import os
import time

import torch
import torch.nn as nn

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from jepa_subspace.losses import sigreg, independence_reg, shuffle_independence_reg, axis_reg
from jepa_subspace.train import lr_at
from jepa_subspace.toy2 import matched_axis_reg, kurtosis, best_perm
from jepa_subspace.toy import mcc, lin_r2
from experiments_lauf6.mixed_data import KINDS, RANGES, sample_mixed_factors, jitter_mixed, render_mixed
from experiments_lauf18.real_mixed_data import sample_real_mixed, jitter_real_mixed
from experiments_lauf6.mixed_vit import _g
from experiments_bench.bench_pretrained import mlp_r2

WORLDS = {"A": "mixed", "B": "real"}
CONDS = ["A_passend", "A_gleich", "A_keine", "B_passend", "B_gleich", "B_keine"]


def spearman(x, y):
    def rank(t):
        return torch.argsort(torch.argsort(t)).float()
    return torch.corrcoef(torch.stack([rank(x), rank(y)]))[0, 1]


def make_batch(cfg, world, device):
    b = cfg["batch_per_domain"]
    if world == "B":
        lat, phys, shape = sample_real_mixed(b, _g)
        _, phys2 = jitter_real_mixed(phys, _g, cfg["jitter_step"])
    else:
        lat, phys, shape = sample_mixed_factors(b, _g)
        _, phys2 = jitter_mixed(lat, _g, cfg["jitter_step"])
    lo = torch.tensor([r[0] for r in RANGES], device=device)
    hi = torch.tensor([r[1] for r in RANGES], device=device)
    delta = (phys2 - phys).to(device) / (hi - lo)
    v0 = render_mixed(phys, shape, 32).to(device)
    v1 = render_mixed(phys2, shape, 32).to(device)
    noise = cfg.get("pixel_noise", 0.03)
    x = normalize(torch.cat([(v0 + noise * torch.randn_like(v0)).clamp(0, 1),
                             (v1 + noise * torch.randn_like(v1)).clamp(0, 1)]))
    return x, delta, b, lat.to(device), phys.to(device)


BLOCK = 1  # set in main()


def fac_reg(zf, cond):
    if cond.endswith("keine"):
        return zf.sum() * 0.0
    if cond.endswith("passend"):
        return matched_axis_reg(zf, [k for k in KINDS for _ in range(BLOCK)])  # each dim of block b gets KINDS[b]
    return axis_reg(zf, "uniform")  # *_gleich


def block_independence_reg(z, eps=1e-5):
    """independence_reg restricted to pairs of dims that lie in DIFFERENT blocks."""
    zs = (z - z.mean(0)) / (z.std(0) + eps)
    n, d = zs.shape
    blk = torch.arange(d, device=z.device) // BLOCK
    cross = blk[:, None] != blk[None, :]
    c = (zs.T @ zs) / n
    q = zs ** 2
    q = (q - q.mean(0)) / (q.std(0) + eps)
    cq = (q.T @ q) / n
    return (c[cross] ** 2).mean() + (cq[cross] ** 2).mean()


def block_shuffle_independence_reg(z, n_dirs=64, t_max=4.0, n_t=17, eps=1e-5):
    """shuffle_independence_reg, but rows are permuted per BLOCK (all dims of a block together):
    compares the joint with the product of the block marginals."""
    zs = (z - z.mean(0)) / (z.std(0) + eps)
    n, d = zs.shape
    nb = d // BLOCK
    perm = torch.argsort(torch.rand(n, nb, device=z.device), dim=0)          # one permutation per block
    idx = perm.repeat_interleave(BLOCK, dim=1)                                 # same permutation for all dims of a block
    zp = torch.gather(zs, 0, idx)
    a = torch.randn(d, n_dirs, device=z.device, dtype=z.dtype)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(0.0, t_max, n_t, device=z.device, dtype=z.dtype)
    p, q = (zs @ a).unsqueeze(-1) * t, (zp @ a).unsqueeze(-1) * t
    err = (torch.cos(p).mean(0) - torch.cos(q).mean(0)) ** 2 + (torch.sin(p).mean(0) - torch.sin(q).mean(0)) ** 2
    w = torch.exp(-0.5 * t ** 2)
    return (torch.trapezoid(err * w, t, dim=-1) * n).mean()


def regularizer(z_views, cfg, cond, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total = 0.0
    for z in z_views:
        iso = sigreg(z[:, : z_dim - fac_dim], cfg["sigreg_dirs"])
        zf = z[:n_shapes, z_dim - fac_dim:]
        fac = fac_reg(zf, cond)
        indep = block_independence_reg(zf) + block_shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
    return total / len(z_views)


def eval_metrics(model, cfg, world, device, n=4000):
    _g.manual_seed(999)
    if world == "B":
        lat, phys, shape = sample_real_mixed(n, _g)
    else:
        lat, phys, shape = sample_mixed_factors(n, _g)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = model(img)
    h, z = h.float().cpu(), z.float().cpu()
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    # phys-normalized targets
    lo = torch.tensor([r[0] for r in RANGES]); hi = torch.tensor([r[1] for r in RANGES])
    phn = (phys - lo) / (hi - lo) * 2 - 1
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    # mcc_rank: best permutation over 5! by mean |spearman| vs phys
    best_perm_val, best_p = -1, None
    zfn = (zf - zf.mean(0)) / zf.std(0)
    first = [b * BLOCK for b in range(5)]  # single-dim spearman on the first dim of each block (comparability only)
    for p in itertools.permutations(range(5)):
        vals = [abs(float(spearman(zfn[:, first[p[j]]], phn[:, j]))) for j in range(5)]
        m = sum(vals) / 5
        if m > best_perm_val:
            best_perm_val, best_p = m, p
    rank_per_factor = {["scale", "pos_x", "pos_y", "hue", "bg"][j]: round(abs(float(spearman(zfn[:, first[best_p[j]]], phn[:, j]))), 3) for j in range(5)}
    mcc_phys = float((torch.tensor([abs(float(torch.corrcoef(torch.stack([zfn[:, first[best_p[j]]], phn[:, j]]))[0, 1])) for j in range(5)]).mean()))
    phys_kurt = [round(float(((phn[:, j] - phn[:, j].mean()) ** 4).mean() / phn[:, j].var() ** 2 - 3), 2) for j in range(5)]
    # block level: R2 of each factor from each block (linear least squares, rank-transformed targets)
    rk = torch.argsort(torch.argsort(phn, 0), 0).float(); rk = (rk - rk.mean(0)) / rk.std(0)
    ntr = n * 3 // 4
    R = torch.zeros(5, 5)
    for b in range(5):
        Xb = torch.cat([zf[:, b * BLOCK:(b + 1) * BLOCK], torch.ones(n, 1)], 1)
        for j in range(5):
            w = torch.linalg.lstsq(Xb[:ntr], rk[:ntr, j:j + 1]).solution
            res_ = rk[ntr:, j:j + 1] - Xb[ntr:] @ w
            R[b, j] = 1 - (res_ ** 2).sum() / ((rk[ntr:, j] - rk[ntr:, j].mean()) ** 2).sum()
    bp = max(itertools.permutations(range(5)), key=lambda p: sum(float(R[p[j], j]) for j in range(5)))
    block_r2 = {["scale", "pos_x", "pos_y", "hue", "bg"][j]: round(float(R[bp[j], j]), 3) for j in range(5)}
    res = {"block_mcc_r2": round(sum(block_r2.values()) / 5, 3), "block_r2_per_factor": block_r2,
           "block_r2_matrix": [[round(float(x), 3) for x in row] for row in R],
           "mcc_rank": round(best_perm_val, 3), "mcc_phys_pearson": round(mcc_phys, 3),
           "rank_per_factor": rank_per_factor, "kurt_axes": [round(k, 2) for k in kurtosis(zf).tolist()],
           "phys_kurtosis": phys_kurt,
           "h_mlp_r2_pos_y": mlp_r2(h, phn[:, 2:3], epochs=150),
           "h_mlp_r2_pos_x": mlp_r2(h, phn[:, 1:2], epochs=150),
           "sub_mcc_lat": mcc(zf, latc) if world == "A" else None}
    return res


def train_run(cfg, cond, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    rp = os.path.join(run_dir, "results.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    world = cond[0]  # 'A' or 'B'
    torch.manual_seed(seed)
    _g.manual_seed(seed)
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], 0 if cfg["head"] == "shared" else cfg["fac_dim"]).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + 5, 256), nn.GELU(),
                             nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + list(pred_net.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n, _, _ = make_batch(cfg, world, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        zv = z.view(2, -1, cfg["z_dim"])
        pred = ((pred_net(torch.cat([zv[0], torch.zeros_like(delta)], 1)) - zv[1]) ** 2).mean()  # no delta
        reg = regularizer(zv, cfg, cond, n)
        loss = (1 - cfg["lam"]) * pred + cfg["lam"] * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite at {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 2000 == 0:
            print(f"  [{cond} s{seed}] {step+1}/{cfg['steps']} loss {loss.item():.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    res = {"condition": cond, "seed": seed, "steps": cfg["steps"], "world": world,
           "train_minutes": (time.time() - t0) / 60}
    res.update(eval_metrics(model, cfg, world, device))
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=5600)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--conds", nargs="*", default=CONDS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--head", choices=["shared", "linear"], default="shared")
    ap.add_argument("--out", default="experiments_lauf21/results_v21")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    global BLOCK
    BLOCK = args.block
    cfg["fac_dim"] = 5 * args.block
    cfg["head"] = args.head
    cfg["fac_head"] = True
    cfg["shuffle_indep"] = True
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        for cond in args.conds:
            rd = os.path.join(args.out, f"{cond}_s{seed}")
            print(f"== {cond} seed {seed}", flush=True)
            r = train_run(cfg, cond, seed, rd, device)
            print(f"   mcc_rank {r['mcc_rank']:.3f} mcc_phys {r['mcc_phys_pearson']:.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
