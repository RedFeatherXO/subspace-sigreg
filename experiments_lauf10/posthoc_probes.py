"""Lauf 10 (ideenmotor [NEXT] lauf10_posthoc_probes): eval-only Posthoc auf bestehenden ckpts.
Kein Training. ckpts: v7_night (dSprites 64px) + v9_10k (mixed 32px). v4/v5 night haben keine ckpt.pt.
Pro ckpt+seed auf ~20k samples: h/z -> MLP-R2 + linear-R2 pro Faktor, PCA-Topachsen h vs pos_y, FFT pos_y-Sweep auf z.
Usage: python -u -m experiments_lauf10.posthoc_probes --out experiments_lauf10/posthoc_results.json
"""
import argparse
import glob
import json
import math
import os

import torch
import torch.nn.functional as F

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize, sample_factors, render_shapes
from jepa_subspace.toy import lin_r2
from experiments_bench.bench_pretrained import mlp_r2
from experiments_lauf6.mixed_data import sample_mixed_factors, render_mixed
from experiments_lauf7.dsprites_vit import _latent_to_img, sample_latents, lat_to_unit, IMG

N = 8000


def enc(model, imgs, device, bs=128):
    model.eval()
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], bs):
            h, z = model(imgs[i:i + bs].to(device))
            hs.append(h.float().cpu()); zs.append(z.float().cpu())
    return torch.cat(hs), torch.cat(zs)


def probes(h, z, facs, names):
    """facs: [N, k] normalized continuous factors. Returns dict of R2 per factor for h (mlp+lin) and z (lin)."""
    out = {}
    for j, nm in enumerate(names):
        y = facs[:, j:j + 1]
        out[f"h_mlp_{nm}"] = round(mlp_r2(h, y, epochs=150), 3)
        out[f"h_lin_{nm}"] = round(lin_r2(h, y), 3)
        out[f"z_lin_{nm}"] = round(lin_r2(z, y), 3)
    # PCA top axes of h vs first factor (pos_y index given by caller via names order)
    hc = h - h.mean(0)
    u, s, v = torch.pca_lowrank(hc, q=5)
    for j, nm in enumerate(names[:1] if False else []):
        pass
    return out, v


def fft_pos_sweep_z(model, device, kind):
    """Sweep pos_y with integer period, FFT of z axes, argmax hit at target freq."""
    N_SWEEP = 512
    FREQ = 7
    t = torch.arange(N_SWEEP) / N_SWEEP
    g = torch.Generator().manual_seed(7)
    if kind == "mixed":
        lat, phys, shape = sample_mixed_factors(N_SWEEP, g)
        # factor 2 = pos_y in mixed latents (scale,posx,posy,hue,bg order? use RANGES idx 2)
        mid = (torch.tensor([-0.45, -0.45]) )
        import experiments_lauf6.mixed_data as md
        lo = torch.tensor([r[0] for r in md.RANGES]); hi = torch.tensor([r[1] for r in md.RANGES])
        amp = (hi[2] - lo[2]) / 2 * 0.9
        phys[:, 2] = (lo[2] + hi[2]) / 2 + amp * torch.sin(2 * math.pi * FREQ * t)
        imgs = normalize(render_mixed(phys, shape, 32))
    else:  # dsprites: latent 4 = posY
        lat = sample_latents(N_SWEEP, g)
        nv = lat.float()
        nv[:, 4] = (31 / 2) + (31 / 2 * 0.9) * torch.sin(2 * math.pi * FREQ * t)
        lat = nv.round().clamp(0, 31).long()
        imgs = _latent_to_img(lat).clamp(0, 1)
    _, z = enc(model, imgs, device)
    w = torch.hann_window(N_SWEEP)
    X = torch.fft.rfft(z * w[:, None], dim=0).abs()
    argmax = X[1:].argmax(0) + 1
    return {"freq": FREQ, "argmax_hit": round((argmax == FREQ).float().mean().item(), 3),
            "target_frac": round((X[FREQ] / (X.sum(0) + 1e-9)).mean().item(), 4)}


def run_ckpt(ckpt, kind, device):
    cfg = build_cfg("v3", 10)
    if kind == "dsprites":
        vit = dict(cfg["vit"]); vit["img_size"] = IMG; vit["patch"] = 8
    else:
        vit = dict(cfg["vit"])
    model = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    g = torch.Generator().manual_seed(123)
    if kind == "mixed":
        lat, phys, shape = sample_mixed_factors(N, g)
        imgs = normalize(render_mixed(phys, shape, 32))
        latc = (lat - lat.float().mean(0)) / lat.float().std(0)
        names = ["scale", "pos_x", "pos_y", "hue", "bg"]
        facs = latc
    else:
        lat = sample_latents(N, g)
        imgs = _latent_to_img(lat).clamp(0, 1)
        facs = lat_to_unit(lat)
        names = ["shape", "scale", "orient", "pos_x", "pos_y"]
    h, z = enc(model, imgs, device)
    out, v = probes(h, z, facs, names)
    # PCA top5 of h vs pos_y (last factor)
    hc = h - h.mean(0)
    _, _, vh = torch.pca_lowrank(hc, q=5)
    pca = h @ vh
    out["h_pca_lin_pos_y"] = round(lin_r2(pca, facs[:, -1:]), 3)
    out["fft_z_posy"] = fft_pos_sweep_z(model, device, kind)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf10/posthoc_results.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {"v7_night_dsprites": {}, "v9_10k_mixed": {}}
    for ck in sorted(glob.glob("experiments_lauf7/results_v7_night/delta_baseline_s*/ckpt.pt")):
        seed = ck.split("_s")[-1].split("/")[0]
        print("v7 seed", seed, flush=True)
        res["v7_night_dsprites"][f"s{seed}"] = run_ckpt(ck, "dsprites", device)
    for ck in sorted(glob.glob("experiments_lauf9/results_v9_10k/delta_matched_s*/ckpt.pt")):
        seed = ck.split("_s")[-1].split("/")[0]
        print("v9 seed", seed, flush=True)
        res["v9_10k_mixed"][f"s{seed}"] = run_ckpt(ck, "mixed", device)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    for grp, seeds in res.items():
        print("==", grp)
        for s, r in seeds.items():
            print(" ", s, {k: r[k] for k in list(r)[:8]}, "fft", r["fft_z_posy"])


if __name__ == "__main__":
    main()
