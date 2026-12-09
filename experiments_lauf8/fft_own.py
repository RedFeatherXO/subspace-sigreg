"""FFT-Spektroskopie eval-only auf EIGENEN delta-Backbones (Autor: FFT auf eigene ckpts, N=1024).

CPU-only, kein Training. Laedt ckpt.pt aus v7_night (dSprites, delta_baseline), sweept jeden der
5 diskreten Latenten ueber N=1024 mit ganzzahligen Perioden und prueft, ob die FFT von h und z
Peaks exakt auf der Zielfrequenz hat. Nullmodelle: untrainiertes Netz + Random-Projektionen.
Usage: python -u -m experiments_lauf8.fft_own --ckpt experiments_lauf7/results_v7_night/delta_baseline_s0/ckpt.pt --out experiments_lauf8/fft_own_results.json
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from experiments_lauf7.dsprites_vit import _latent_to_img, NUM_VALS, IMG

N_SWEEP = 1024
FREQS = [3, 5, 7, 11, 13]  # integer periods over the sweep -> no spectral leakage


def sweep_latents():
    """For each factor k: latent k oscillates sinusoidally over the sweep (rounded to int),
    all other latents fixed at mid. Returns imgs [5*N,3,64,64], freqs."""
    g = torch.Generator().manual_seed(7)
    base = torch.stack([torch.tensor(nv // 2) for nv in NUM_VALS])
    t = torch.arange(N_SWEEP) / N_SWEEP
    imgs = []
    for k in range(5):
        lat = base.repeat(N_SWEEP, 1)
        mid = NUM_VALS[k] // 2
        amp = (NUM_VALS[k] - 1) / 2 * 0.9
        vals = mid + amp * torch.sin(2 * math.pi * FREQS[k] * t)
        lat[:, k] = vals.round().clamp(0, NUM_VALS[k] - 1).long()
        imgs.append(_latent_to_img(lat))
    return torch.cat(imgs)  # [5*N,3,64,64]


def peak_report(x, freqs):
    """x: [5*N, d]. Returns per arm (factor k) the argmax frequency index per dim, restricted to
    the expected bin freqs[k]. Score = mean magnitude at target bin / mean magnitude overall."""
    N = N_SWEEP
    w = torch.hann_window(N)
    arms = []
    for k in range(5):
        sig = x[k * N:(k + 1) * N]  # [N, d]
        X = torch.fft.rfft(sig * w[:, None], dim=0).abs()  # [N//2+1, d]
        target = freqs[k]
        score = (X[target] / (X.sum(0) + 1e-9)).mean().item()
        argmax = X[1:].argmax(0) + 1  # [d]
        hit = (argmax == target).float().mean().item()
        arms.append({"factor": k, "freq": target, "target_frac": round(score, 4), "argmax_hit": round(hit, 4)})
    return arms


def encode(model, imgs, device, bs=64):
    model.eval()
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], bs):
            h, z = model(imgs[i:i + bs].to(device))
            hs.append(h.float().cpu())
            zs.append(z.float().cpu())
    return torch.cat(hs), torch.cat(zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments_lauf7/results_v7_night/delta_baseline_s0/ckpt.pt")
    ap.add_argument("--out", default="experiments_lauf8/fft_own_results.json")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device("cpu")

    cfg = build_cfg("v3", 10)
    vit = dict(cfg["vit"]); vit["img_size"] = IMG; vit["patch"] = 8
    model = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
    sd = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)

    imgs = sweep_latents()
    imgs = imgs + 0.05 * torch.randn(imgs.shape[0], 3, IMG, IMG, generator=torch.Generator().manual_seed(3))
    imgs = imgs.clamp(0, 1)

    h, z = encode(model, imgs, device)
    g = torch.Generator().manual_seed(0)
    h_rand = h @ torch.randn(h.shape[1], 32, generator=g)
    z_rand = z @ torch.randn(z.shape[1], 32, generator=g)

    # untrained null
    model_u = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
    torch.manual_seed(123)
    model_u = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
    h_u, z_u = encode(model_u, imgs, device)

    res = {
        "ckpt": args.ckpt, "n_sweep": N_SWEEP, "freqs": FREQS,
        "trained_h": peak_report(h, FREQS),
        "trained_z": peak_report(z, FREQS),
        "randproj_h": peak_report(h_rand, FREQS),
        "randproj_z": peak_report(z_rand, FREQS),
        "untrained_h": peak_report(h_u, FREQS),
        "untrained_z": peak_report(z_u, FREQS),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    for k in ("trained_h", "trained_z", "randproj_h", "untrained_h"):
        print(k, [(a["factor"], a["target_frac"], a["argmax_hit"]) for a in res[k]], flush=True)


if __name__ == "__main__":
    main()
