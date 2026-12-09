"""Lauf 13 pilot: pos_y/pos_x fest in z verdrahtet (sin/cos), matched-Regel nur auf fac-Teil.
ideenmotor [NEXT] lauf13_pos_wired_pilot. z=64: [0:57]=projector, [57:59]=sin/cos pos, [59:64]=fac_head.
Usage: python -u -m experiments_lauf13.v13 --steps 4000 --seeds 0 1 --amp --out experiments_lauf13/results_v13_pilot
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from jepa_subspace.losses import sigreg, independence_reg, shuffle_independence_reg
from jepa_subspace.train import lr_at
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits
from jepa_subspace.toy import mcc, lin_r2
from experiments_lauf6.mixed_data import KINDS, sample_mixed_factors, jitter_mixed, render_mixed, RANGES
from experiments_lauf6.mixed_vit import make_batch, _g
from experiments_bench.bench_pretrained import mlp_r2
from experiments_lauf11.v11 import matched_reg

POS_DIM = 2


def wire_z(model, x, lat_unit):
    """z = [projector[:, :57], sin/cos(pos), fac_head]. lat_unit: [n,5] normalized latents."""
    h = model.backbone(x)
    zp = model.projector(h)  # [n, z_dim - fac]
    fac = model.fac_head(h)  # [n, fac]
    pos = lat_unit[:, 1:3]  # pos_x, pos_y  [n,2]
    pos_sc = torch.sin(math.pi * pos)  # [n, 2]
    if pos_sc.shape[0] * 2 == zp.shape[0]:
        pos_sc = pos_sc.repeat(2, 1)  # both views share the latent
    keep = zp.shape[1] - POS_DIM  # projector out (z_dim-fac) minus pos dims; fac appended separately
    z = torch.cat([zp[:, :keep], pos_sc, fac], 1)  # [n, z_dim]
    return h, z


def regularizer(z, cfg):
    fac = z[:, -cfg["fac_dim"]:]
    iso = sigreg(z[:, : z.shape[1] - cfg["fac_dim"] - POS_DIM], cfg["sigreg_dirs"])
    indep = independence_reg(fac) + shuffle_independence_reg(fac)
    return iso + cfg["fac_weight"] * matched_reg(fac, KINDS) + cfg["indep_weight"] * indep


def train_run(cfg, seed, run_dir, device):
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
        x, delta, n, lat, phys = make_batch(cfg, device)
        latc = (lat - lat.float().mean(0)) / lat.float().std(0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            h, z = wire_z(model, x, latc.float())
        z = z.float()
        z_views = z.view(2, -1, cfg["z_dim"])
        z1, z2 = z_views[0], z_views[1]
        pred = ((pred_net(torch.cat([z1, delta], 1)) - z2) ** 2).mean()
        reg = regularizer(z_views[0], cfg) + regularizer(z_views[1], cfg)
        loss = (1 - cfg["lam"]) * pred + cfg["lam"] * reg / 2
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite at {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  [wired s{seed}] {step+1}/{cfg['steps']} loss {loss.item():.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    _g.manual_seed(999)
    lat, phys, shape = sample_mixed_factors(4000, _g)
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = wire_z(model, img, latc.to(device).float())
    h, z = h.float().cpu(), z.float().cpu()
    zf = z[:, -cfg["fac_dim"]:]
    res = {"seed": seed, "steps": cfg["steps"], "sub_mcc": mcc(zf, latc),
           "address_hits": address_hits(best_perm(zf, latc)), "kurt_axes": kurtosis(zf).tolist(),
           "full_posy": lin_r2(z[:, -cfg["fac_dim"] - POS_DIM: -cfg["fac_dim"]], latc[:, 2:3]),
           "h_mlp_r2_pos_y": mlp_r2(h, latc[:, 2:3], epochs=150),
           "train_minutes": (time.time() - t0) / 60}
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf13/results_v13_pilot")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["fac_dim"] = 5
    cfg["fac_head"] = True
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        rd = os.path.join(args.out, f"wired_s{seed}")
        print(f"== wired seed {seed}", flush=True)
        r = train_run(cfg, seed, rd, device)
        print(f"   mcc {r['sub_mcc']:.3f} full_posy {r['full_posy']:+.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
