"""Lauf 12: posthoc probes auf scale-ckpts (eval-only). Layer-Sweep h_l + z + PCA + FFT pos_y.
Usage: python -u -m experiments_lauf12.scale_probes --out experiments_lauf12/posthoc_scale_results.json
"""
import argparse
import glob
import json
import math
import os

import torch

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import sample_factors, render_shapes, normalize
from jepa_subspace.toy import lin_r2
from experiments_bench.bench_pretrained import mlp_r2

N = 6000  # eval-only, GPU (OOM-guard: 12k x 12 layers war zu viel)
FACTOR_NAMES = ["scale", "pos_x", "pos_y", "hue", "bg"]


def layer_feats(model, imgs, device, bs=64):
    """Return list of per-layer mean-pooled features + final h + z. no_grad: no graph retention."""
    bb = model.backbone
    with torch.no_grad():
        t = bb.patch_embed(imgs.to(device)).flatten(2).transpose(1, 2) + bb.pos
        layers = []
        for blk in bb.blocks.layers:
            t = blk(t)
            layers.append(t.mean(1).float().cpu())
        h = bb.norm(t.mean(1)).float().cpu()
        z = model.projector(h.to(device))
        if model.fac_head is not None:
            z = torch.cat([z, model.fac_head(h.to(device))], 1)
    return layers, h, z.float().cpu()


def batch_layers(model, imgs, device, bs=64):
    L = None; hs, zs = [], []
    for i in range(0, imgs.shape[0], bs):
        l, h, z = layer_feats(model, imgs[i:i + bs], device)
        if L is None:
            L = [[] for _ in l]
        for j, x in enumerate(l):
            L[j].append(x)
        hs.append(h); zs.append(z)
    return [torch.cat(x) for x in L], torch.cat(hs), torch.cat(zs)


def fft_posy(model, device, size):
    N_SWEEP = 512
    FREQ = 11
    t = torch.arange(N_SWEEP) / N_SWEEP
    g = torch.Generator().manual_seed(7)
    f, shp = sample_factors(N_SWEEP, generator=g)
    lo, hi = -0.45, 0.45
    f[:, 2] = lo + (hi - lo) * 0.5 * (1 + torch.sin(2 * math.pi * FREQ * t))
    imgs = normalize(render_shapes(f, shp, size))
    _, _, z = batch_layers(model, imgs, device, bs=128)
    w = torch.hann_window(N_SWEEP)
    X = torch.fft.rfft(z * w[:, None], dim=0).abs()
    argmax = X[1:].argmax(0) + 1
    return {"argmax_hit": round((argmax == FREQ).float().mean().item(), 3),
            "target_frac": round((X[FREQ] / (X.sum(0) + 1e-9)).mean().item(), 4)}


def run_ckpt(ckpt, device):
    cfg = build_cfg("scale", 10)
    head = 0 if "baseline" in ckpt else cfg["fac_dim"]
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    g = torch.Generator().manual_seed(123)
    f, shp = sample_factors(N, generator=g)
    fc = (f - f.mean(0)) / f.std(0)
    imgs = normalize(render_shapes(f, shp, cfg["img_size"]))
    layers, h, z = batch_layers(model, imgs, device)
    out = {"h_lin_posy": round(lin_r2(h, fc[:, 2:3]), 3),
           "h_mlp_posy": round(mlp_r2(h, fc[:, 2:3], epochs=150), 3),
           "z_lin_posy": round(lin_r2(z, fc[:, 2:3]), 3),
           "layer_lin_posy": [round(lin_r2(l, fc[:, 2:3]), 3) for l in layers],
           "layer_lin_posx": [round(lin_r2(l, fc[:, 1:2]), 3) for l in layers]}
    hc = h - h.mean(0)
    _, _, v = torch.pca_lowrank(hc, q=10)
    pca = h @ v
    out["h_pca10_lin_posy"] = round(lin_r2(pca, fc[:, 2:3]), 3)
    out["fft_z_posy"] = fft_posy(model, device, cfg["img_size"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf12/posthoc_scale_results.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for ck in sorted(glob.glob("experiments_scale/results_scale/*/ckpt.pt")):
        d = os.path.basename(os.path.dirname(ck))
        print("==", d, flush=True)
        res[d] = run_ckpt(ck, device)
        print("  h_lin_posy", res[d]["h_lin_posy"], "max layer", max(res[d]["layer_lin_posy"]), "z_lin", res[d]["z_lin_posy"], "pca10", res[d]["h_pca10_lin_posy"], "fft", res[d]["fft_z_posy"], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
