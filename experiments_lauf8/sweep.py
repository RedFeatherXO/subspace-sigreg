"""Lauf 8 Stufe 0: 2D-Sweep lambda x reg_start auf mixed Shapes, Trajektorien loggen.
Reuse experiments_lauf6.mixed_vit Bausteine. Usage: python -m experiments_lauf8.sweep --out experiments_lauf8/results_sweep0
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
from jepa_subspace.toy import mcc, lin_r2
from jepa_subspace.toy2 import kurtosis, best_perm, address_hits
from experiments_lauf6.mixed_data import KINDS, sample_mixed_factors, jitter_mixed, render_mixed
from experiments_bench.bench_pretrained import mlp_r2

_g = torch.Generator()


def make_batch(cfg, device):
    b = cfg["batch_per_domain"]
    lat, phys, shape = sample_mixed_factors(b, _g)
    lat2, phys2 = jitter_mixed(lat, _g, cfg["jitter_step"])
    from experiments_lauf6.mixed_data import RANGES
    lo = torch.tensor([r[0] for r in RANGES], device=device)
    hi = torch.tensor([r[1] for r in RANGES], device=device)
    delta = (phys2 - phys).to(device) / (hi - lo)
    v0 = render_mixed(phys, shape, 32).to(device)
    v1 = render_mixed(phys2, shape, 32).to(device)
    n = cfg.get("pixel_noise", 0.03)
    x = normalize(torch.cat([(v0 + n * torch.randn_like(v0)).clamp(0, 1), (v1 + n * torch.randn_like(v1)).clamp(0, 1)]))
    return x, delta, b, lat.to(device)


def run(cfg, lam, reg_start, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    rp = os.path.join(run_dir, "results.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    torch.manual_seed(seed)
    _g.manual_seed(seed)
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + 5, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + list(pred_net.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    traj = []
    model.train()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n, _ = make_batch(cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            _, z = model(x)
        z = z.float()
        z1, z2 = z[:n], z[n:]
        pred = ((pred_net(torch.cat([z1, delta], 1)) - z2) ** 2).mean()
        iso = z[:, : cfg["z_dim"] - cfg["fac_dim"]]
        reg = sigreg(iso, cfg["sigreg_dirs"]) if step >= reg_start else z.sum() * 0.0
        loss = (1 - lam) * pred + lam * reg
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 250 == 0:
            traj.append({"step": step + 1, "loss": round(loss.item(), 4)})
    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    _g.manual_seed(999)
    lat, phys, shape = sample_mixed_factors(4000, _g)
    with torch.no_grad():
        h, z = model(normalize(render_mixed(phys, shape, 32).to(device)))
    h, z = h.float().cpu(), z.float().cpu()
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    res = {"lam": lam, "reg_start": reg_start, "seed": seed, "steps": cfg["steps"],
           "sub_mcc": mcc(zf, latc), "dep": None, "h_posy": mlp_r2(h, latc[:, 2:3]),
           "kurt_mean": float(kurtosis(zf).mean()), "traj": traj}
    from jepa_subspace.toy import dep_from_others
    res["dep"] = dep_from_others(zf)
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf8/results_sweep0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lams", nargs="*", type=float, default=[0.01, 0.05, 0.2])
    ap.add_argument("--starts", nargs="*", type=int, default=[0, 500, 2000])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg("v3", args.steps)
    cfg["fac_dim"] = 5; cfg["fac_head"] = True
    os.makedirs(args.out, exist_ok=True)
    for lam in args.lams:
        for st in args.starts:
            rd = os.path.join(args.out, f"lam{lam}_start{st}_s{args.seed}")
            print(f"== lam={lam} start={st}", flush=True)
            r = run(cfg, lam, st, args.seed, rd, device)
            print(f"   mcc {r['sub_mcc']:.3f} h_posy {r['h_posy']:+.3f} dep {r['dep']:.3f} kurt {r['kurt_mean']:+.2f}", flush=True)


if __name__ == "__main__":
    main()
