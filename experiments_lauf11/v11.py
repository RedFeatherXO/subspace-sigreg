"""Lauf 11 pilot: matched-Regel ohne pos-Achsen (delta_matched_posfree) vs volle matched (Kontrolle).
Abgeleitet aus Lauf-10-Posthoc (pos_y in h PCA ~0.5, in z weg). Reuse mixed_vit loop.
Usage: python -u -m experiments_lauf11.v11 --steps 4000 --seeds 0 1 --amp --out experiments_lauf11/results_v11_pilot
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
from jepa_subspace.losses import sigreg, independence_reg, shuffle_independence_reg
from jepa_subspace.train import lr_at
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits, epps_pulley
from jepa_subspace.toy import mcc, lin_r2
from experiments_lauf6.mixed_data import KINDS, RANGES, sample_mixed_factors, jitter_mixed, render_mixed
from experiments_lauf6.mixed_vit import make_batch, _g
from experiments_bench.bench_pretrained import mlp_r2

CONDITIONS = ["delta_matched", "delta_matched_posfree"]
# KINDS order: scale, pos_x, pos_y, hue, bg -> pos axes (idx 1,2) free in posfree
KINDS_POSFREE = ["laplace", None, None, "uniform", "laplace"]


def matched_reg(z, kinds):
    vals = [epps_pulley(z[:, i:i + 1], k) for i, k in enumerate(kinds) if k is not None]
    return sum(vals) / len(kinds)


def regularizer(z_views, cfg, cond, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total, parts = 0.0, {"iso": 0.0, "fac": 0.0, "indep": 0.0}
    for z in z_views:
        iso = sigreg(z[:, : z_dim - fac_dim], cfg["sigreg_dirs"])
        zf = z[:n_shapes, z_dim - fac_dim:]
        kinds = KINDS_POSFREE if cond == "delta_matched_posfree" else KINDS
        fac = matched_reg(zf, kinds)
        indep = independence_reg(zf)
        if cfg.get("shuffle_indep"):
            indep = indep + shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
        parts["iso"] += iso.item(); parts["fac"] += fac.item(); parts["indep"] += indep.item()
    v = len(z_views)
    return total / v, {k: x / v for k, x in parts.items()}


def train_run(cfg, condition, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    rp = os.path.join(run_dir, "results.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    torch.manual_seed(seed)
    _g.manual_seed(seed)
    head = cfg["fac_dim"]
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + 5, 256), nn.GELU(),
                             nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + list(pred_net.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n_shapes, _, _ = make_batch(cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        z_views = z.view(2, -1, cfg["z_dim"])
        z1, z2 = z_views[0], z_views[1]
        z2_hat = pred_net(torch.cat([z1, delta], 1))
        pred = ((z2_hat - z2) ** 2).mean()
        reg, _ = regularizer(z_views, cfg, condition, n_shapes)
        loss = (1 - cfg["lam"]) * pred + cfg["lam"] * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite at {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  [{condition} s{seed}] {step+1}/{cfg['steps']} loss {loss.item():.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    _g.manual_seed(999)
    lat, phys, shape = sample_mixed_factors(4000, _g)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = model(img)
    h = h.float().cpu(); z = z.float().cpu()
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    res = {"condition": condition, "seed": seed, "steps": cfg["steps"],
           "sub_mcc": mcc(zf, latc), "address_hits": address_hits(best_perm(zf, latc)),
           "kurt_axes": kurtosis(zf).tolist(),
           "h_mlp_r2_pos_y": mlp_r2(h, latc[:, 2:3], epochs=150),
           "h_mlp_r2_pos_x": mlp_r2(h, latc[:, 1:2], epochs=150),
           "full_posy": lin_r2(z, latc[:, 2:3]), "full_posx": lin_r2(z, latc[:, 1:2]),
           "train_minutes": (time.time() - t0) / 60}
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--conds", nargs="*", default=CONDITIONS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf11/results_v11_pilot")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["shapes_only"] = True
    cfg["fac_dim"] = 5
    cfg["fac_head"] = True
    cfg["shuffle_indep"] = True
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        for cond in args.conds:
            rd = os.path.join(args.out, f"{cond}_s{seed}")
            print(f"== {cond} seed {seed}", flush=True)
            r = train_run(cfg, cond, seed, rd, device)
            print(f"   mcc {r['sub_mcc']:.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f} full_posy {r['full_posy']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
