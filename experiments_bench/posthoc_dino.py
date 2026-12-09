"""Post-hoc fac_head on FROZEN features (des Autors Idee IDEE_AUTOR_POSTHOC_DINOV2.md, mit devil4-Kontrollen).

Question: does an information-rich backbone alone give ordered Schubladen, or is the matched
rule the ordering mechanism? Train a linear fac_head h->5 with matched/uniform rule on:
  dino      : frozen DINOv2 vits14 features (224px upsampled Shapes)
  ours_h    : our own h from results_v5_long/delta_baseline_s0 (32px ViT)
  random    : untrained ViT features (control) + gaussian noise features (control)
  noreg     : linear head trained by plain MSE on factors only (no distribution rule)
Plus UNTRAINED projections of DINOv2 features (PCA top-5, 5 random linear) -> MCC without any training.
Metrics: sub_mcc, dep_others, kurtosis per axis, lin_r2, h_mlp_r2_pos_y. Seeds >= 3 for trained heads.
Usage: python -m experiments_bench.posthoc_dino --steps 2000 --seeds 0 1 2 --out experiments_bench/posthoc_results.json
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_subspace.data import sample_factors, render_shapes, normalize
from jepa_subspace.losses import independence_reg, shuffle_independence_reg
from jepa_subspace.toy import mcc, lin_r2, dep_from_others
from jepa_subspace.toy2 import matched_axis_reg, kurtosis, best_perm, address_hits
from jepa_subspace.toy2 import KINDS
from experiments_diag.toy2_ext import quantile_match

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def shapes_images(n, seed, img_size=32):
    g = torch.Generator().manual_seed(seed)
    factors, shape = sample_factors(n, generator=g)
    return render_shapes(factors, shape, 32), factors


def dino_features(img32, backbone, device):
    x = F.interpolate(img32, size=(224, 224), mode="bilinear", align_corners=False)
    x = x.to(device)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    feats = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 64):
            feats.append(backbone(x[i:i + 64].to(device)))
    return torch.cat(feats).cpu()


def our_features(img32, ckpt_path, device):
    from jepa_subspace.model import Encoder
    ck = torch.load(ckpt_path, map_location=device)
    enc = Encoder({"img_size": 32, "patch": 4, "dim": 192, "depth": 6, "heads": 3}, 512, 64, 0).to(device)
    enc.load_state_dict(ck["model"])
    enc.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, img32.shape[0], 128):
            h, _ = enc(normalize(img32[i:i + 128].to(device)))
            feats.append(h.float().cpu())
    return torch.cat(feats)


def random_features(img32, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(img32.shape[0], 192, generator=g)


def train_head(h_train, lat_train, rule, steps, seed, lam=0.5):
    """Linear head h->5 trained with prediction=MSE to factors (noreg) or distribution rule."""
    torch.manual_seed(seed)
    head = nn.Linear(h_train.shape[1], 5)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for step in range(steps):
        z = head(h_train)
        if rule == "noreg":
            loss = ((z - lat_train) ** 2).mean()
        else:
            if rule == "matched":
                reg = matched_axis_reg(z, KINDS)
            elif rule == "uniform":
                from jepa_subspace.losses import axis_reg
                reg = axis_reg(z, "uniform")
            elif rule == "quantile":
                reg = quantile_match(z, KINDS)
            indep = independence_reg(z) + shuffle_independence_reg(z)
            loss = lam * reg + (1 - lam) * indep
        opt.zero_grad(); loss.backward(); opt.step()
    return head


def eval_head(head, h_eval, lat_eval):
    with torch.no_grad():
        z = head(h_eval)
    perm = best_perm(z, lat_eval)
    return {"sub_mcc": mcc(z, lat_eval), "sub_lin_r2": lin_r2(z, lat_eval),
            "dep_others": dep_from_others(z), "address_hits": address_hits(perm),
            "kurt_axes": kurtosis(z).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--out", default="experiments_bench/posthoc_results.json")
    ap.add_argument("--our-ckpt", default="results_v3_pilot/baseline_s0/ckpt.pt")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    print("loading DINOv2 vits14 ...", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).to(device).eval()

    img_tr, lat_tr = shapes_images(args.n_train, 777)
    img_ev, lat_ev = shapes_images(4000, 999)
    print("features ...", flush=True)
    h_dino_tr = dino_features(img_tr, dino, device)
    h_dino_ev = dino_features(img_ev, dino, device)
    h_ours_tr = our_features(img_tr, args.our_ckpt, device) if os.path.exists(args.our_ckpt) else None
    h_ours_ev = our_features(img_ev, args.our_ckpt, device) if h_ours_tr is not None else None
    h_rand_tr = random_features(img_tr, 555)
    h_rand_ev = random_features(img_ev, 556)

    lat_tr_s = (lat_tr - lat_tr.mean(0)) / lat_tr.std(0)
    lat_ev_s = (lat_ev - lat_ev.mean(0)) / lat_ev.std(0)

    # untrained projections of DINOv2 features (no head training)
    for name, proj in [("pca5", None), ("rand5", None)]:
        if name == "pca5":
            u, s, v = torch.pca_lowrank(h_dino_ev, q=5)
            z = h_dino_ev @ v
        else:
            g = torch.Generator().manual_seed(1)
            w = torch.randn(h_dino_ev.shape[1], 5, generator=g)
            z = h_dino_ev @ w
        perm = best_perm(z, lat_ev_s)
        rows.append({"arm": f"dino_{name}_untrained", "sub_mcc": mcc(z, lat_ev_s),
                     "address_hits": address_hits(perm), "kurt_axes": kurtosis(z).tolist(),
                     "dep_others": dep_from_others(z)})
        print(f"dino_{name}_untrained: mcc {rows[-1]['sub_mcc']:.3f}", flush=True)

    arms = [
        ("dino", h_dino_tr, h_dino_ev),
        ("ours_h", h_ours_tr, h_ours_ev),
        ("random", h_rand_tr, h_rand_ev),
    ]
    for arm, h_tr, h_ev in arms:
        if h_tr is None:
            continue
        for rule in ("matched", "uniform", "noreg"):
            for seed in args.seeds:
                head = train_head(h_tr, lat_tr_s, rule, args.steps, seed)
                r = eval_head(head, h_ev, lat_ev_s)
                r.update({"arm": arm, "rule": rule, "seed": seed})
                rows.append(r)
                print(f"{arm:8s} {rule:8s} s{seed}  mcc {r['sub_mcc']:.3f}  addr {r['address_hits']:.2f}  "
                      f"dep {r['dep_others']:.3f}  kurt {[round(k,1) for k in r['kurt_axes']]}", flush=True)
                json.dump(rows, open(args.out, "w"), indent=2)
    json.dump(rows, open(args.out, "w"), indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
