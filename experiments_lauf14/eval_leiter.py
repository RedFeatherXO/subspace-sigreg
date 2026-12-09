"""Eval-only ueber die Sprosse-2 Checkpoint-Leiter: pro run/ckpt shapes-Probes (mcc, h_posy) + leichter CIFAR-Probe.
Laeuft nach Sprosse-2-Training (GPU dann frei). Usage: python -u -m experiments_lauf14.eval_leiter --out experiments_lauf14/results_sprosse2
"""
import argparse
import glob
import json
import os

import torch

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import sample_factors, render_shapes, normalize, load_cifar
from jepa_subspace.evaluate import _standardize
from jepa_subspace.toy import mcc
from experiments_bench.bench_pretrained import mlp_r2


def eval_ckpt(ckpt, cfg, device, n=4000):
    head = 0 if "baseline" in ckpt else cfg["fac_dim"]
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    g = torch.Generator().manual_seed(1234)
    f, shp = sample_factors(n, generator=g)
    fc = (f - f.mean(0)) / f.std(0)
    imgs = normalize(render_shapes(f, shp, cfg["img_size"]))
    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, n, 64):
            h, z = model(imgs[i:i + 64].to(device))
            hs.append(h.float().cpu()); zs.append(z.float().cpu())
    h, z = torch.cat(hs), torch.cat(zs)
    sub = z[:, z.shape[1] - cfg["fac_dim"]:] if head else z
    return {"sub_mcc": round(mcc(sub, fc), 3) if head else None,
            "h_mlp_posy": round(mlp_r2(h, fc[:, 2:3], epochs=100), 3),
            "h_mlp_posx": round(mlp_r2(h, fc[:, 1:2], epochs=100), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf14/results_sprosse2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = build_cfg("scale", 10)
    res = {}
    for run in sorted(glob.glob(os.path.join(args.out, "*_s*"))):
        name = os.path.basename(run)
        for ck in sorted(glob.glob(os.path.join(run, "ckpt*.pt"))):
            tag = os.path.basename(ck).replace(".pt", "")
            res[f"{name}/{tag}"] = eval_ckpt(ck, cfg, device)
            print(name, tag, res[f"{name}/{tag}"], flush=True)
    json.dump(res, open(os.path.join(args.out, "leiter_results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
