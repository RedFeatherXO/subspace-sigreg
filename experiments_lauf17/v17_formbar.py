"""Lauf 17 "Formbare Position" (Autor DRINGEND 13:12): spitze pos_y-Ziehung in der Welt,
matched-Regel inkl. neuer pos-Form vs uniform-pos vs delta_only. 3 Seeds x 20000 steps.
Reuse v15 loop. Usage: python -u -m experiments_lauf17.v17_formbar --steps 20000 --seeds 0 1 2 --amp --out experiments_lauf17/results_v17_formbar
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
from experiments_lauf6.mixed_vit import _g
from experiments_bench.bench_pretrained import mlp_r2

CONDITIONS = ["formbar_matched", "formbar_uniform", "formbar_only"]
KINDS_NEW = ["laplace", "uniform", "laplace", "uniform", "laplace"]  # pos_y spitz
B_POS = 0.12  # Laplace-scale pos_y
EDGE_PROB = 0.05  # Anteil uniform ueber volle Range (Rand-Positionen bleiben)


def sample_formbar(n, g):
    """mixed factors, aber pos_y (idx 2) spitz: Laplace(b=0.12) um 0 + 5% uniform full-range."""
    lat, phys, shape = sample_mixed_factors(n, g)
    u = torch.rand(n, generator=g) - 0.5
    lap = -B_POS * torch.sign(u) * torch.log(1 - 2 * u.abs() + 1e-9)
    edge = torch.rand(n, generator=g) < EDGE_PROB
    full = (torch.rand(n, generator=g) * 2 - 1) * 0.45
    phys[:, 2] = torch.where(edge, full, lap.clamp(-0.45, 0.45))
    return lat, phys, shape


def make_batch(cfg, device):
    b = cfg["batch_per_domain"]
    lat, phys, shape = sample_formbar(b, _g)
    lat2, phys2 = jitter_mixed(lat, _g, cfg["jitter_step"])
    # pos_y der zweiten View auch aus neuer Ziehung? jitter bleibt klein — delta sauber ueber phys
    lo = torch.tensor([r[0] for r in RANGES], device=device)
    hi = torch.tensor([r[1] for r in RANGES], device=device)
    delta = (phys2 - phys).to(device) / (hi - lo)
    v0 = render_mixed(phys, shape, 32).to(device)
    v1 = render_mixed(phys2, shape, 32).to(device)
    noise = cfg.get("pixel_noise", 0.03)
    x = normalize(torch.cat([(v0 + noise * torch.randn_like(v0)).clamp(0, 1),
                             (v1 + noise * torch.randn_like(v1)).clamp(0, 1)]))
    return x, delta, b, lat.to(device), phys.to(device)


def fac_reg(zf, cond):
    if cond == "formbar_only":
        return zf.sum() * 0.0
    kinds = KINDS_NEW if cond == "formbar_matched" else KINDS
    return sum(epps_pulley(zf[:, i:i + 1], k) for i, k in enumerate(kinds)) / len(kinds)


def regularizer(z_views, cfg, cond, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total = 0.0
    for z in z_views:
        iso = sigreg(z[:, : z_dim - fac_dim], cfg["sigreg_dirs"])
        zf = z[:n_shapes, z_dim - fac_dim:]
        fac = fac_reg(zf, cond)
        indep = independence_reg(zf) + shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
    return total / len(z_views)


def train_run(cfg, cond, seed, run_dir, device):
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
    # Eval auf NEUER Welt (gleiche Ziehung)
    _g.manual_seed(999)
    lat, phys, shape = sample_formbar(4000, _g)
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = model(img)
    h, z = h.float().cpu(), z.float().cpu()
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    perm = best_perm(zf, latc)
    per_axis = {}
    names = ["scale", "pos_x", "pos_y", "hue", "bg"]
    for j, nm in enumerate(names):
        # beste Achse je Faktor
        c = (zf - zf.mean(0)) / zf.std(0)
        f = latc[:, j]
        per_axis[nm] = round(float((c.T @ f / len(f)).abs().max()), 3)
    res = {"cond": cond, "seed": seed, "steps": cfg["steps"], "sub_mcc": mcc(zf, latc),
           "per_axis_corr": per_axis, "kurt_axes": kurtosis(zf).tolist(),
           "kurt_pos_axis": round(float(kurtosis(zf[:, 2:3]).item()), 2),
           "h_mlp_r2_pos_y": mlp_r2(h, latc[:, 2:3], epochs=150),
           "z_lin_posy": lin_r2(z, latc[:, 2:3]),
           "manip_pos_axis_corr": per_axis["pos_y"],
           "train_minutes": (time.time() - t0) / 60}
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--conds", nargs="*", default=CONDITIONS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf17/results_v17_formbar")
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
            print(f"   mcc {r['sub_mcc']:.3f} h_posy {r['h_mlp_r2_pos_y']:+.3f} z_posy {r['z_lin_posy']:+.3f} kurt_pos {r['kurt_pos_axis']:+.2f} per_axis {r['per_axis_corr']}", flush=True)


if __name__ == "__main__":
    main()
