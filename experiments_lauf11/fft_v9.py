"""FFT pos_y-Sweep auf v9_10k mixed ckpts (ressourcenwaechter CPU-Job, N=1024, Hann, Nullmodell untrainiert).
Usage: python -u -m experiments_lauf11.fft_v9 --out experiments_lauf11/fft_v9_results.json
"""
import argparse
import glob
import json
import math
import os

import torch

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from experiments_lauf6.mixed_data import RANGES, sample_mixed_factors, render_mixed

N_SWEEP = 1024
FREQ = 13


def sweep_posy():
    g = torch.Generator().manual_seed(7)
    lat, phys, shape = sample_mixed_factors(N_SWEEP, g)
    lo = torch.tensor([r[0] for r in RANGES]); hi = torch.tensor([r[1] for r in RANGES])
    t = torch.arange(N_SWEEP) / N_SWEEP
    phys[:, 2] = (lo[2] + hi[2]) / 2 + (hi[2] - lo[2]) / 2 * 0.9 * torch.sin(2 * math.pi * FREQ * t)
    return normalize(render_mixed(phys, shape, 32))


def hit(model, imgs, device, bs=128):
    model.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], bs):
            _, z = model(imgs[i:i + bs].to(device))
            zs.append(z.float().cpu())
    z = torch.cat(zs)
    w = torch.hann_window(N_SWEEP)
    X = torch.fft.rfft(z * w[:, None], dim=0).abs()
    argmax = X[1:].argmax(0) + 1
    return {"argmax_hit": round((argmax == FREQ).float().mean().item(), 3),
            "target_frac": round((X[FREQ] / (X.sum(0) + 1e-9)).mean().item(), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf11/fft_v9_results.json")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device("cpu")
    cfg = build_cfg("v3", 10)
    imgs = sweep_posy()
    res = {"n_sweep": N_SWEEP, "freq": FREQ, "seeds": {}, "untrained": None}
    for ck in sorted(glob.glob("experiments_lauf9/results_v9_10k/delta_matched_s*/ckpt.pt")):
        seed = ck.split("_s")[-1].split("/")[0]
        m = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
        sd = torch.load(ck, map_location="cpu")
        m.load_state_dict(sd["model"] if "model" in sd else sd)
        res["seeds"][f"s{seed}"] = hit(m, imgs, device)
        print("v9 s", seed, res["seeds"][f"s{seed}"], flush=True)
    torch.manual_seed(123)
    mu = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
    res["untrained"] = hit(mu, imgs, device)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("untrained", res["untrained"])


if __name__ == "__main__":
    main()
