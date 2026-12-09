"""One training run (one condition, one seed) with checkpoint/resume."""
import csv
import json
import math
import os
import time

import torch

from .data import (shapes_batch, cifar_to_float, aug_natural, aug_shapes, normalize,
                   sample_factors, render_shapes, jitter_factors)
from .losses import sigreg, axis_reg, independence_reg, shuffle_independence_reg, prediction_loss
from .model import Encoder
from .evaluate import evaluate

# condition -> (distribution of the factor subspace or None for plain LeJEPA)
CONDITIONS = {
    "baseline": None,            # isotropic Gaussian on all of z (plain LeJEPA)
    "split_free": "free",        # own subspace, no distribution rule (control)
    "split_gauss": "gaussian",   # control: own subspace, but Gaussian axes (rotation not identifiable)
    "split_uniform": "uniform",  # idea: own subspace with uniform, independent axes for shapes data
}


def lr_at(step, cfg):
    warm = cfg["warmup_steps"]
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    p = (step - warm) / max(1, cfg["steps"] - warm)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * p))


def regularizer(z_views, cfg, fac_dist, n_shapes):
    """Average over views of the distribution rules."""
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    total, parts = 0.0, {"iso": 0.0, "fac": 0.0, "indep": 0.0}
    for z in z_views:
        if fac_dist is None:
            iso = sigreg(z, cfg["sigreg_dirs"])
            fac = indep = torch.zeros((), device=z.device)
        else:
            iso = sigreg(z[:, :z_dim - fac_dim], cfg["sigreg_dirs"])
            zf = z[:n_shapes, z_dim - fac_dim:]  # factor subspace, shapes samples only
            if fac_dist == "free":
                fac = indep = torch.zeros((), device=z.device)
            else:
                fac = axis_reg(zf, fac_dist)
                indep = independence_reg(zf)
                if cfg.get("shuffle_indep"):
                    indep = indep + shuffle_independence_reg(zf)
        total = total + iso + cfg["fac_weight"] * fac + cfg["indep_weight"] * indep
        parts["iso"] += iso.item()
        parts["fac"] += fac.item()
        parts["indep"] += indep.item()
    v = len(z_views)
    return total / v, {k: x / v for k, x in parts.items()}


def make_batch(cifar, cfg, device):
    b = cfg["batch_per_domain"]
    if cfg.get("views") == "jitter":  # every view re-rendered with slightly moved factors
        f, shp = sample_factors(b, device=device)
        views = [render_shapes(jitter_factors(f, cfg["jitter_step"]), shp, cfg["img_size"])
                 for _ in range(cfg["n_views"])]
        views = [(v + cfg["pixel_noise"] * torch.randn_like(v)).clamp(0, 1) for v in views]
        return normalize(torch.cat(views)), b
    xs, _, _ = shapes_batch(b, cfg["img_size"], device)
    if cfg.get("shapes_only"):
        views = [aug_shapes(xs) for _ in range(cfg["n_views"])]
        return normalize(torch.cat(views)), b
    idx = torch.randint(0, cifar["x_train"].shape[0], (b,), device=device)
    xc = cifar_to_float(cifar["x_train"][idx])
    up = cfg.get("cifar_up")
    if up and xc.shape[-1] != up:
        xc = torch.nn.functional.interpolate(xc, size=(up, up), mode="bilinear", align_corners=False)
    views = [torch.cat([aug_shapes(xs), aug_natural(xc)]) for _ in range(cfg["n_views"])]
    return normalize(torch.cat(views)), b


def train_run(cfg, condition, seed, run_dir, cifar, device, status_cb=None):
    os.makedirs(run_dir, exist_ok=True)
    result_path = os.path.join(run_dir, "results.json")
    if os.path.exists(result_path):
        return json.load(open(result_path))

    torch.manual_seed(seed)
    fac_dist = CONDITIONS[condition]
    head = cfg["fac_dim"] if (cfg.get("fac_head") and fac_dist is not None) else 0
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    start = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]

    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["step", "loss", "pred", "iso", "fac", "indep", "lr", "sec_per_step"])

    model.train()
    t0, t_last = time.time(), time.time()
    for step in range(start, cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, n_shapes = make_batch(cifar, cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()  # losses (cos/sin of the CF test) always in fp32
        z_views = z.view(cfg["n_views"], -1, cfg["z_dim"])
        pred = prediction_loss(z_views, n_global=min(2, cfg["n_views"]))
        reg, parts = regularizer(z_views, cfg, fac_dist, n_shapes)
        lam = cfg["lam"]
        loss = (1 - lam) * pred + lam * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % cfg["log_every"] == 0 or step == cfg["steps"] - 1:
            sps = (time.time() - t_last) / cfg["log_every"]
            t_last = time.time()
            row = [step + 1, loss.item(), pred.item(), parts["iso"], parts["fac"], parts["indep"],
                   opt.param_groups[0]["lr"], sps]
            writer.writerow(row)
            log_f.flush()
            if status_cb:
                status_cb(step=step + 1, sec_per_step=sps,
                          losses={"loss": row[1], "pred": row[2], "iso": row[3], "fac": row[4], "indep": row[5]})
        if (step + 1) % cfg["ckpt_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ckpt_path)
            torch.save({"model": model.state_dict(), "step": step + 1},
                       ckpt_path.replace(".pt", f"_{step + 1}.pt"))  # Checkpoint-Leiter (Sprosse 2)
    log_f.close()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": cfg["steps"]}, ckpt_path)

    if status_cb:
        status_cb(phase="evaluating")
    res = evaluate(model, cfg, cifar, device)
    res.update({"condition": condition, "seed": seed, "steps": cfg["steps"],
                "train_minutes": (time.time() - t0) / 60})
    json.dump(res, open(result_path, "w"), indent=2)
    return res
