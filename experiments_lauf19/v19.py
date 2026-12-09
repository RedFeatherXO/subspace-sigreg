"""Lauf 4 GPU pilot: delta-conditioned prediction on the real ViT + Shapes stack.

Reuses jepa_subspace: build_cfg, Encoder, evaluate, losses, data (jitter views with known factors).
Idea: the predictor gets the known factor change delta between two views and must predict z2
from (z1, delta):  z2_hat = P(z1, delta).  This can only work if z1 encodes the factors
(esp. position).  Conditions:
  no_delta       : plain z1~z2 prediction (control, same as v3 baseline)
  delta_baseline : delta-prediction, sigreg on all of z
  delta_uniform  : delta-prediction + linear fac head + uniform rule on the fac subspace
Usage: python -m experiments_lauf4.delta_vit --preset v3 --steps 1500 --seeds 0 1 --out experiments_lauf4/results_v4_pilot
"""
import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import sample_factors, render_shapes, jitter_factors, normalize, FACTOR_RANGES, SHAPE_FACTORS
from jepa_subspace.losses import sigreg, axis_reg, independence_reg, shuffle_independence_reg, prediction_loss
import jepa_subspace.evaluate as _ev
_orig_render = _ev.render_shapes
_ev.render_shapes = lambda *a, **k: _orig_render(*a, **k).transpose(-1, -2)  # lauf19: Messung transponiert
from jepa_subspace.evaluate import evaluate
from jepa_subspace.train import lr_at

CONDITIONS = ["delta_baseline"]


def make_delta_batch(cfg, device):
    """Two views of the same shape; delta = standardized factor change between them."""
    b = cfg["batch_per_domain"]
    f, shp = sample_factors(b, device=device)
    f2 = jitter_factors(f, cfg["jitter_step"])
    v0 = render_shapes(f, shp, cfg["img_size"])
    v1 = render_shapes(f2, shp, cfg["img_size"])
    noise = cfg.get("pixel_noise", 0.03)
    v0 = (v0 + noise * torch.randn_like(v0)).clamp(0, 1).transpose(-1, -2)  # lauf19: Bilder transponieren
    v1 = (v1 + noise * torch.randn_like(v1)).clamp(0, 1).transpose(-1, -2)
    lo = torch.tensor([FACTOR_RANGES[k][0] for k in SHAPE_FACTORS], device=device)
    hi = torch.tensor([FACTOR_RANGES[k][1] for k in SHAPE_FACTORS], device=device)
    delta = (f2 - f) / (hi - lo)  # in units of the factor range
    x = normalize(torch.cat([v0, v1]))
    return x, delta, b


def regularizer(z_views, cfg, fac_dist, n_shapes):
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total, parts = 0.0, {"iso": 0.0, "fac": 0.0, "indep": 0.0}
    for z in z_views:
        if fac_dist is None:
            iso = sigreg(z, cfg["sigreg_dirs"])
            fac = indep = torch.zeros((), device=z.device)
        else:
            iso = sigreg(z[:, :z_dim - fac_dim], cfg["sigreg_dirs"])
            zf = z[:n_shapes, z_dim - fac_dim:]
            fac = axis_reg(zf, fac_dist)
            indep = independence_reg(zf)
            if cfg.get("shuffle_indep"):
                indep = indep + shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
        parts["iso"] += iso.item(); parts["fac"] += fac.item(); parts["indep"] += indep.item()
    v = len(z_views)
    return total / v, {k: x / v for k, x in parts.items()}


def train_run(cfg, condition, seed, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    result_path = os.path.join(run_dir, "results.json")
    if os.path.exists(result_path):
        return json.load(open(result_path))
    torch.manual_seed(seed)
    use_fac = condition == "delta_uniform"
    fac_dist = "uniform" if use_fac else None
    head = cfg["fac_dim"] if (cfg.get("fac_head") and use_fac) else 0
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    pred_net = nn.Sequential(nn.Linear(cfg["z_dim"] + len(SHAPE_FACTORS), 256), nn.GELU(),
                             nn.Linear(256, 256), nn.GELU(), nn.Linear(256, cfg["z_dim"])).to(device)
    params = list(model.parameters()) + (list(pred_net.parameters()) if condition != "no_delta" else [])
    # no_delta keeps no predictor on purpose (pure LeJEPA control); no_delta_pred has it for capacity fairness
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    model.train()
    t0 = time.time()
    for step in range(cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, delta, n_shapes = make_delta_batch(cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        z_views = z.view(2, -1, cfg["z_dim"])
        z1, z2 = z_views[0], z_views[1]
        if condition == "no_delta":
            pred = prediction_loss(z_views, n_global=2)
        elif condition == "no_delta_pred":
            # same predictor capacity as delta arms, but delta replaced by zeros
            z2_hat = pred_net(torch.cat([z1, torch.zeros_like(delta)], 1))
            pred = ((z2_hat - z2) ** 2).mean()
        elif condition == "delta_permuted":
            # delta shuffled across the batch: breaks the z1<->delta pairing
            perm = torch.randperm(delta.shape[0], device=device)
            z2_hat = pred_net(torch.cat([z1, delta[perm]], 1))
            pred = ((z2_hat - z2) ** 2).mean()
        elif condition == "delta_only":
            # predictor sees only delta, no z1 at all
            z2_hat = pred_net(torch.cat([torch.zeros_like(z1), delta], 1))
            pred = ((z2_hat - z2) ** 2).mean()
        else:
            z2_hat = pred_net(torch.cat([z1, delta], 1))
            pred = ((z2_hat - z2) ** 2).mean()
        reg, _ = regularizer(z_views, cfg, fac_dist, n_shapes)
        lam = cfg["lam"]
        loss = (1 - lam) * pred + lam * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 200 == 0:
            print(f"  [{condition} s{seed}] step {step+1}/{cfg['steps']} loss {loss.item():.4f} "
                  f"pred {pred.item():.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)

    torch.save({"model": model.state_dict(), "step": cfg["steps"]}, os.path.join(run_dir, "ckpt.pt"))
    res = evaluate(model, cfg, None, device)
    res.update({"condition": condition, "seed": seed, "steps": cfg["steps"],
                "train_minutes": (time.time() - t0) / 60})
    json.dump(res, open(result_path, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--steps", type=int, default=5600)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--conds", nargs="*", default=CONDITIONS)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="experiments_lauf19/results_v19")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["shapes_only"] = True
    cfg["fac_dim"] = 5
    cfg["fac_head"] = True
    cfg["shuffle_indep"] = True
    os.makedirs(args.out, exist_ok=True)
    json.dump({k: v for k, v in cfg.items() if k != "vit"}, open(os.path.join(args.out, "config.json"), "w"), indent=2, default=str)
    print(f"device={device} steps={cfg['steps']} jitter={cfg.get('jitter_step')} lam={cfg['lam']}", flush=True)
    for seed in args.seeds:
        for cond in args.conds:
            rd = os.path.join(args.out, f"{cond}_s{seed}")
            print(f"== {cond} seed {seed} -> {rd}", flush=True)
            r = train_run(cfg, cond, seed, rd, device)
            pos = {k: v for k, v in r.items() if "pos" in k or k in ("mcc_subspace", "shapes_sub_dep_others", "shape_acc_h")}
            print(f"   done: { {k: (round(v,3) if isinstance(v,float) else v) for k,v in pos.items()} }", flush=True)


if __name__ == "__main__":
    main()
