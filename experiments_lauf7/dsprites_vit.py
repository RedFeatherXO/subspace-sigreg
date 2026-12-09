"""Lauf 7: dSprites (externe Validierung, Autor). Eigener Generator nach dSprites-Definition
(64x64, diskret: shape 3, scale 6, orientation 40, posX/posY 32). delta aus GT-Latent-Diffs.
Conditions: no_delta vs delta_baseline. ViT 64px/patch8. Metrics: h_mlp_r2_pos_x/y, sub_mcc, lin_r2.
Usage: python -m experiments_lauf7.dsprites_vit --steps 2000 --seeds 0 1 --out experiments_lauf7/results_v7_pilot
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.losses import sigreg
from jepa_subspace.train import lr_at
from jepa_subspace.toy import mcc, lin_r2
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits
from experiments_bench.bench_pretrained import mlp_r2

IMG = 64
N_SHAPE, N_SCALE, N_ORIENT, N_POS = 3, 6, 40, 32
# factor order: shape, scale, orientation, posX, posY
NUM_VALS = [N_SHAPE, N_SCALE, N_ORIENT, N_POS, N_POS]


def _latent_to_img(lat):
    """lat: [n,5] integer latents -> [n,3,64,64] float images (dSprites-style: white shape on black)."""
    n = lat.shape[0]
    img = torch.zeros(n, 1, IMG, IMG)
    yy, xx = torch.meshgrid(torch.arange(IMG), torch.arange(IMG), indexing="ij")
    cx = 16 + lat[:, 3] * (32 / (N_POS - 1))  # posX 0..32
    cy = 16 + lat[:, 4] * (32 / (N_POS - 1))
    s = 6 + lat[:, 1] * 2.0  # scale 6..16
    ang = lat[:, 2] * (2 * math.pi / N_ORIENT)
    u = (xx[None] - cx[:, None, None]) * torch.cos(ang)[:, None, None] + (yy[None] - cy[:, None, None]) * torch.sin(ang)[:, None, None]
    v = -(xx[None] - cx[:, None, None]) * torch.sin(ang)[:, None, None] + (yy[None] - cy[:, None, None]) * torch.cos(ang)[:, None, None]
    shape = lat[:, 0]
    square = (u.abs() < s[:, None, None] * 0.6) & (v.abs() < s[:, None, None] * 0.6)
    ellipse = (u ** 2 + v ** 2) < (s[:, None, None] * 0.7) ** 2
    # heart approx
    a = u / (s[:, None, None] + 1e-6); b = v / (s[:, None, None] + 1e-6)
    heart = ((a ** 2 + b ** 2 - 1) ** 3 - a ** 2 * b ** 3) < 0
    mask = torch.where(shape[:, None, None] == 0, square, torch.where(shape[:, None, None] == 1, ellipse, heart))
    img[:, 0] = mask.float()
    return img.repeat(1, 3, 1, 1)


def sample_latents(n, g):
    return torch.stack([torch.randint(0, nv, (n,), generator=g) for nv in NUM_VALS], 1)


def sample_pairs(n, g):
    a = sample_latents(n, g)
    b = sample_latents(n, g)
    return a, b


def lat_to_unit(lat):
    """integer latents -> ~unit-variance continuous (divide by num_values)."""
    nv = torch.tensor(NUM_VALS, dtype=torch.float32)
    return (lat.float() / nv) * 2 - 1


_g = torch.Generator()


def make_batch(cfg, device):
    b = cfg["batch_per_domain"]
    la, lb = sample_pairs(b, _g)
    x = torch.cat([_latent_to_img(la), _latent_to_img(lb)]).to(device)
    x = x + 0.05 * torch.randn_like(x)
    x = x.clamp(0, 1)
    delta = (lat_to_unit(lb) - lat_to_unit(la)).to(device)
    return x, delta, b, lat_to_unit(la).to(device)


def train_run(cfg, condition, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    rp = os.path.join(run_dir, "results.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    torch.manual_seed(seed)
    _g.manual_seed(seed)
    vit = dict(cfg["vit"]); vit["img_size"] = IMG; vit["patch"] = 8
    model = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + 5, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + (list(pred_net.parameters()) if condition != "no_delta" else [])
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n, _ = make_batch(cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        z1, z2 = z[:n], z[n:]
        if condition == "no_delta":
            pred = ((z1 - z2) ** 2).mean()
        else:
            pred = ((pred_net(torch.cat([z1, delta], 1)) - z2) ** 2).mean()
        reg = sigreg(z, cfg["sigreg_dirs"])
        loss = (1 - cfg["lam"]) * pred + cfg["lam"] * reg
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  [{condition} s{seed}] {step+1}/{cfg['steps']} loss {loss.item():.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))

    _g.manual_seed(999)
    la, _ = sample_pairs(4000, _g)
    lat = lat_to_unit(la)
    with torch.no_grad():
        h, z = model(_latent_to_img(la).to(device))
    h, z = h.float().cpu(), z.float().cpu()
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    perm = best_perm(zf, lat)
    res = {"condition": condition, "seed": seed, "steps": cfg["steps"],
           "sub_mcc": mcc(zf, lat), "sub_lin_r2": lin_r2(zf, lat), "address_hits": address_hits(perm),
           "kurt": kurtosis(zf).tolist(),
           "h_mlp_r2_pos_x": mlp_r2(h, lat[:, 3:4]), "h_mlp_r2_pos_y": mlp_r2(h, lat[:, 4:5]),
           "train_minutes": (time.time() - t0) / 60}
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--conds", nargs="*", default=["no_delta", "delta_baseline"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf7/results_v7_pilot")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["fac_dim"] = 5
    cfg["fac_head"] = True
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        for cond in args.conds:
            rd = os.path.join(args.out, f"{cond}_s{seed}")
            print(f"== {cond} seed {seed}", flush=True)
            r = train_run(cfg, cond, seed, rd, device)
            print(f"   mcc {r['sub_mcc']:.3f} h_posx {r['h_mlp_r2_pos_x']:+.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
