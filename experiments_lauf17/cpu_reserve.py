"""CPU-Reserve-Jobs (ideenmotor C1+C2+C3, 13:10): eval-only auf bestehenden ckpts + log.csv-Auswertung.
C1: h-vs-z pos_y Probes auf v11/v13 ckpts. C2: FFT pos_y auf Sprosse-2 40k-ckpts (pos-Band bei Langlauf?).
C3: Sprosse-2 log.csv Trajektorien (ab welchem step waechst der Regel-Vorsprung?).
Usage: python -u -m experiments_lauf17.cpu_reserve --out experiments_lauf17/cpu_reserve_results.json
"""
import argparse
import glob
import json
import math
import os

import torch

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize, sample_factors, render_shapes
from jepa_subspace.toy import lin_r2
from experiments_lauf6.mixed_data import sample_mixed_factors, render_mixed
from experiments_bench.bench_pretrained import mlp_r2


def probes_ckpt(ckpt, kind, device, n=4000):
    cfg = build_cfg("v3", 10)
    if kind == "dsprites64":
        from experiments_lauf7.dsprites_vit import _latent_to_img, sample_latents, lat_to_unit, IMG
        vit = dict(cfg["vit"]); vit["img_size"] = IMG; vit["patch"] = 8
    else:
        vit = dict(cfg["vit"])
    head = 0 if "baseline" in ckpt else cfg["fac_dim"]
    model = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    g = torch.Generator().manual_seed(123)
    if kind == "dsprites64":
        lat = sample_latents(n, g)
        imgs = _latent_to_img(lat).clamp(0, 1)
        facs = lat_to_unit(lat)
    else:
        lat, phys, shape = sample_mixed_factors(n, g)
        imgs = normalize(render_mixed(phys, shape, 32))
        facs = (lat - lat.float().mean(0)) / lat.float().std(0)
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, n, 128):
            h, z = model(imgs[i:i + 128].to(device))
            hs.append(h.float().cpu()); zs.append(z.float().cpu())
    h, z = torch.cat(hs), torch.cat(zs)
    return {"h_lin_posy": round(lin_r2(h, facs[:, 2:3]), 3),
            "h_mlp_posy": round(mlp_r2(h, facs[:, 2:3], epochs=100), 3),
            "z_lin_posy": round(lin_r2(z, facs[:, 2:3]), 3)}


def fft_posy_ckpt(ckpt, size, device, n_sweep=512, freq=13):
    cfg = build_cfg("v3", 10)
    if size == 96:
        cfg = build_cfg("scale", 10)
    vit = dict(cfg["vit"])
    head = 0 if "baseline" in ckpt else cfg["fac_dim"]
    model = Encoder(vit, cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    g = torch.Generator().manual_seed(7)
    f, shp = sample_factors(n_sweep, generator=g)
    t = torch.arange(n_sweep) / n_sweep
    f[:, 2] = 0.0 + 0.45 * 0.9 * torch.sin(2 * math.pi * freq * t)
    imgs = normalize(render_shapes(f, shp, size))
    zs = []
    with torch.no_grad():
        for i in range(0, n_sweep, 128):
            _, z = model(imgs[i:i + 128].to(device))
            zs.append(z.float().cpu())
    z = torch.cat(zs)
    w = torch.hann_window(n_sweep)
    X = torch.fft.rfft(z * w[:, None], dim=0).abs()
    argmax = X[1:].argmax(0) + 1
    return {"argmax_hit": round((argmax == freq).float().mean().item(), 3)}


def logcsv_traj(run_dir):
    import csv
    p = os.path.join(run_dir, "log.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    return {"n_steps": len(rows), "loss_first": float(rows[0]["loss"]), "loss_last": float(rows[-1]["loss"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf17/cpu_reserve_results.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    res = {"C1_v11_v13": {}, "C2_fft_sprosse2": {}, "C3_logcsv": {}}
    for ck in sorted(glob.glob("experiments_lauf11/results_v11_pilot/*/ckpt.pt")) + sorted(glob.glob("experiments_lauf13/results_v13_pilot/*/ckpt.pt")):
        d = os.path.basename(os.path.dirname(ck))
        res["C1_v11_v13"][d] = probes_ckpt(ck, "mixed", device)
        print("C1", d, res["C1_v11_v13"][d], flush=True)
    for ck in sorted(glob.glob("experiments_lauf14/results_sprosse2/*/ckpt.pt")):
        d = os.path.basename(os.path.dirname(ck))
        res["C2_fft_sprosse2"][d] = fft_posy_ckpt(ck, 96, device)
        print("C2", d, res["C2_fft_sprosse2"][d], flush=True)
    for rd in sorted(glob.glob("experiments_lauf14/results_sprosse2/*_s*")):
        d = os.path.basename(rd)
        res["C3_logcsv"][d] = logcsv_traj(rd)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("done")


if __name__ == "__main__":
    main()
