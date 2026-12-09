"""Lauf 6 pilot: mixed-distribution shapes + delta-prediction, matched vs uniform fac rule.

Question (Nordstern): on images with non-uniform factors (scale/bg Laplace), does the matched
per-axis rule (u,u,u,u,L,L... i.e. KINDS) beat all-uniform in sub_mcc / address_hits?
Conditions: delta_matched (delta-pred + matched_axis_reg on fac head) vs delta_uniform.
Reuses jepa_subspace (Encoder, evaluate-style probes via metrics below), delta_vit loop pattern.
Usage: python -m experiments_lauf6.mixed_vit --steps 2000 --seeds 0 1 --out experiments_lauf6/results_v6_pilot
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
from jepa_subspace.toy2 import matched_axis_reg, kurtosis, best_perm, address_hits
from jepa_subspace.toy import mcc, lin_r2
from experiments_lauf6.mixed_data import KINDS, RANGES, sample_mixed_factors, jitter_mixed, render_mixed

CONDITIONS = ["nodelta_matched", "nodelta_uniform", "nodelta_gauss", "nodelta_none"]


def make_batch(cfg, device):
    b = cfg["batch_per_domain"]
    lat, phys, shape = sample_mixed_factors(b, torch.Generator().manual_seed(int(torch.randint(0, 1 << 30, (1,)).item())))
    # use a proper generator stream: re-seed per call via global torch generator
    lat, phys, shape = sample_mixed_factors(b, _g)
    lat2, phys2 = jitter_mixed(lat, _g, cfg["jitter_step"])
    lo = torch.tensor([r[0] for r in RANGES], device=device)
    hi = torch.tensor([r[1] for r in RANGES], device=device)
    delta = (phys2 - phys).to(device) / (hi - lo)
    v0 = render_mixed(phys, shape, 32).to(device)
    v1 = render_mixed(phys2, shape, 32).to(device)
    noise = cfg.get("pixel_noise", 0.03)
    v0 = (v0 + noise * torch.randn_like(v0)).clamp(0, 1)
    v1 = (v1 + noise * torch.randn_like(v1)).clamp(0, 1)
    x = normalize(torch.cat([v0, v1]))
    return x, delta, b, lat.to(device), phys.to(device)


_g = torch.Generator()


def regularizer(z_views, cfg, cond, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total, parts = 0.0, {"iso": 0.0, "fac": 0.0, "indep": 0.0}
    for z in z_views:
        iso = sigreg(z[:, : z_dim - fac_dim], cfg["sigreg_dirs"])
        zf = z[:n_shapes, z_dim - fac_dim :]
        if cond in ("delta_uniform", "nodelta_uniform"):
            from jepa_subspace.losses import axis_reg
            fac = axis_reg(zf, "uniform")
        elif cond in ("delta_gauss", "nodelta_gauss"):
            from jepa_subspace.losses import axis_reg
            fac = axis_reg(zf, "gaussian")  # achsenweise, NICHT sigreg (CLT-blind, devil4)
        elif cond == "delta_all_laplace":  # not used in v18
            from jepa_subspace.losses import axis_reg
            fac = axis_reg(zf, "laplace")  # ALLE 5 Achsen spitz (TESTAUFRAG_AUTOR_ALL_LAPLACE)
        elif cond in ("delta_only", "nodelta_none"):
            fac = zf.sum() * 0.0  # Kontrollarm: KEINE Verteilungsregel (ERGAENZUNG2)
        else:
            fac = matched_axis_reg(zf, KINDS)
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
        z2_hat = pred_net(torch.cat([z1, torch.zeros_like(delta)], 1))  # C-003: no delta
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
    # eval: probes on mixed shapes
    _g.manual_seed(999)
    lat, phys, shape = sample_mixed_factors(4000, _g)
    with torch.no_grad():
        img = normalize(render_mixed(phys, shape, 32).to(device))
        h, z = model(img)
    h = h.float().cpu(); z = z.float().cpu()
    zf = z[:, cfg["z_dim"] - cfg["fac_dim"]:]
    perm = best_perm(zf, lat)
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    zfc = (zf - zf.mean(0)) / zf.std(0)
    names = ["scale", "pos_x", "pos_y", "hue", "bg"]
    per_axis = {nm: round(float((zfc.T @ latc[:, j] / len(latc)).abs().max()), 3) for j, nm in enumerate(names)}
    res = {"condition": condition, "seed": seed, "steps": cfg["steps"], "per_axis": per_axis,
           "sub_mcc": mcc(zf, lat), "sub_lin_r2": lin_r2(zf, lat),
           "address_hits": address_hits(perm),
           "kurt_axes": kurtosis(zf).tolist(),
           "h_mlp_r2_pos_y": None, "train_minutes": (time.time() - t0) / 60}
    # h probe for pos_y (latent col 2)
    from experiments_bench.bench_pretrained import mlp_r2
    res["h_mlp_r2_pos_y"] = mlp_r2(h, lat[:, 2:3])
    res["h_mlp_r2_pos_x"] = mlp_r2(h, lat[:, 1:2])
    json.dump(res, open(rp, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--conds", nargs="*", default=CONDITIONS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf6/results_v6_pilot")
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
        for cond in args.conds:  # seed-major per C-003
            rd = os.path.join(args.out, f"{cond}_s{seed}")
            print(f"== {cond} seed {seed}", flush=True)
            r = train_run(cfg, cond, seed, rd, device)
            print(f"   mcc {r['sub_mcc']:.3f} addr {r['address_hits']:.2f} h_posy {r['h_mlp_r2_pos_y']:+.3f} kurt {[round(k,2) for k in r['kurt_axes']]}", flush=True)


if __name__ == "__main__":
    main()
