"""Lauf 15 pilot: gamma-Gewicht auf pos-Achsen der matched-Regel {0,0.3,1.0} x 2 Seeds x 5600.
Reuse v11 loop. Usage: python -u -m experiments_lauf15.v15 --steps 5600 --seeds 0 1 --amp --out experiments_lauf15/results_v15_pilot
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from jepa_subspace.losses import sigreg, independence_reg, shuffle_independence_reg, axis_reg
from jepa_subspace.train import lr_at
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits, epps_pulley
from jepa_subspace.toy import mcc, lin_r2
from experiments_lauf6.mixed_data import KINDS, sample_mixed_factors, render_mixed
from experiments_lauf6.mixed_vit import make_batch, _g
from experiments_bench.bench_pretrained import mlp_r2

GAMMAS = [0.0, 0.3, 1.0]
POS_IDX = [1, 2]  # pos_x, pos_y in mixed latents


def fac_reg(zf, gamma):
    """matched on non-pos axes + gamma * uniform on pos axes."""
    total = 0.0
    for i, k in enumerate(KINDS):
        if i in POS_IDX:
            total = total + gamma * epps_pulley(zf[:, i:i + 1], "uniform")
        else:
            total = total + epps_pulley(zf[:, i:i + 1], k)
    return total / len(KINDS)


def regularizer(z_views, cfg, gamma, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total = 0.0
    for z in z_views:
        iso = sigreg(z[:, : z_dim - fac_dim], cfg["sigreg_dirs"])
        zf = z[:n_shapes, z_dim - fac_dim:]
        fac = fac_reg(zf, gamma)
        indep = independence_reg(zf) + shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
    return total / len(z_views)


def train_run(cfg, gamma, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    rp = os.path.join(run_dir, "results.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    torch.manual_seed(seed)
    _g.manual_seed(seed)
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + 5, 256), nn.GELU(),
                             nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + list(pred_net.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n, _, _ = make_batch(cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        zv = z.view(2, -1, cfg["z_dim"])
        pred = ((pred_net(torch.cat([zv[0], delta], 1)) - zv[1]) ** 2).mean()
        reg = regularizer(zv, cfg, gamma, n)
        loss = (1 - cfg["lam"]) * pred + cfg["lam"] * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite at {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 1000 == 0:
            print(f"  [g{gamma} s{seed}] {step+1}/{cfg['steps']} loss {loss.item():.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    _g.manual_seed(999)
    lat, phys, shape = sample_mixed_factors(4000, _g)
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = model(img)
    h, z = h.float().cpu(), z.float().cpu()
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    res = {"gamma": gamma, "seed": seed, "steps": cfg["steps"], "sub_mcc": mcc(zf, latc),
           "address_hits": address_hits(best_perm(zf, latc)), "kurt_axes": kurtosis(zf).tolist(),
           "h_mlp_r2_pos_y": mlp_r2(h, latc[:, 2:3], epochs=150),
           "h_mlp_r2_pos_x": mlp_r2(h, latc[:, 1:2], epochs=150),
           "full_posy": lin_r2(z, latc[:, 2:3]), "train_minutes": (time.time() - t0) / 60}
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=5600)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--gammas", nargs="*", type=float, default=GAMMAS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf15/results_v15_pilot")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["fac_dim"] = 5
    cfg["fac_head"] = True
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        for gamma in args.gammas:
            rd = os.path.join(args.out, f"g{gamma}_s{seed}")
            print(f"== gamma {gamma} seed {seed}", flush=True)
            r = train_run(cfg, gamma, seed, rd, device)
            print(f"   mcc {r['sub_mcc']:.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f} full_posy {r['full_posy']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
