"""Benchmark pretrained backbones vs our own checkpoints with the SAME probes as evaluate.py.

Models: DINOv2 ViT-S/14 + ViT-B/14, DINO ViT-S/16 (torch.hub), plus our own ViT checkpoints
from results_v4_night / results_v3_pilot (32px native).

Metrics (comparable to our runs):
  - Shapes: MLP-probe R2 per factor (scale, pos_x, pos_y, hue, bg) on frozen features h
  - CIFAR-10: linear probe accuracy on frozen features
  - ImageNet-normalized 224px input for pretrained; our 32px models get 32px input directly.
Usage: python -m experiments_bench.bench_pretrained --out experiments_bench/bench_results.json
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_subspace.data import (sample_factors, render_shapes, load_cifar, cifar_to_float,
                                FACTOR_RANGES, SHAPE_FACTORS)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def mlp_r2(h, y, hidden=256, epochs=300, lr=1e-3):
    """R2 of an MLP probe h -> y (same spirit as evaluate.py's MLP probes)."""
    n = h.shape[0]
    hs = (h - h.mean(0)) / (h.std(0) + 1e-6)
    net = nn.Sequential(nn.Linear(hs.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    idx = torch.randperm(n)
    tr, te = idx[: n // 2], idx[n // 2:]
    for _ in range(epochs):
        loss = ((net(hs[tr]) - y[tr]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(hs[te])
        r2 = 1 - (((pred - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()).item()
    return r2


def linear_probe_cifar(feats, labels, iters=300):
    """Frozen-feature linear probe accuracy (10 classes)."""
    hs = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    w = torch.zeros(hs.shape[1], 10, device=hs.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=1e-2)
    for _ in range(iters):
        loss = F.cross_entropy(hs @ w, labels)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (hs @ w).argmax(1).eq(labels).float().mean().item()
    return acc


def shapes_eval(backbone, device, n=4000, img_size=224, pretrained=True):
    """Render shapes, upsample if needed, get CLS features, probe each factor."""
    g = torch.Generator().manual_seed(999)
    factors, shape = sample_factors(n, generator=g)
    img = render_shapes(factors, shape, 32)
    if img_size != 32:
        img = F.interpolate(img, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if pretrained:
        img = (img - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    with torch.no_grad():
        feats = []
        for i in range(0, n, 128):
            x = img[i:i + 128].to(device)
            out = backbone(x)
            feats.append(out if out.ndim == 2 else out[:, 0])  # CLS token
        h = torch.cat(feats)
    h = h.cpu()
    res = {}
    for j, name in enumerate(SHAPE_FACTORS):
        y = factors[:, j].unsqueeze(1)
        res[f"r2_{name}"] = mlp_r2(h, y)
    # shape class accuracy (linear)
    hs = (h - h.mean(0)) / (h.std(0) + 1e-6)
    w = torch.zeros(hs.shape[1], 3, requires_grad=True)
    opt = torch.optim.Adam([w], lr=1e-2)
    for _ in range(200):
        loss = F.cross_entropy(hs @ w, shape)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        res["shape_acc"] = (hs @ w).argmax(1).eq(shape).float().mean().item()
    return res


def cifar_eval(backbone, cifar, device, img_size=224, pretrained=True, n=2000):
    x = cifar_to_float(cifar["x_test"][:n])
    y = cifar["y_test"][:n]
    if img_size != 32:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if pretrained:
        x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    with torch.no_grad():
        feats = []
        for i in range(0, n, 128):
            out = backbone(x[i:i + 128].to(device))
            feats.append(out if out.ndim == 2 else out[:, 0])
        h = torch.cat(feats).cpu()
    return linear_probe_cifar(h, y)


def load_hub_model(name, device):
    if name == "dinov2_vits14":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).to(device).eval(), 224, True
    if name == "dinov2_vitb14":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True).to(device).eval(), 224, True
    if name == "dino_deits16":
        return torch.hub.load("facebookresearch/dino", "dino_deitsmall16", pretrained=True).to(device).eval(), 224, True
    raise ValueError(name)


def load_our_vit(ckpt_path, device):
    """Our small ViT from a run checkpoint (Encoder: backbone+projector)."""
    from jepa_subspace.model import Encoder
    ck = torch.load(ckpt_path, map_location=device)
    vit_kwargs = {"img_size": 32, "patch": 4, "dim": 192, "depth": 6, "heads": 3}
    enc = Encoder(vit_kwargs, 512, 64, 0).to(device)  # baseline ckpt: no fac_head
    enc.load_state_dict(ck["model"])
    enc.eval()
    return enc.backbone, 32, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_bench/bench_results.json")
    ap.add_argument("--models", nargs="*", default=["dinov2_vits14", "dinov2_vitb14", "dino_deits16"])
    ap.add_argument("--our-ckpt", default="results_v3_pilot/baseline_s0/ckpt.pt",
                    help="our own checkpoint for comparison")
    args = ap.parse_args()
    device = torch.device("cpu")  # CPU: GPU ist vom Nachtlauf belegt; vermeidet device-mismatch
    cifar = load_cifar("data", device, fake=False)
    rows = []
    for name in args.models:
        print(f"== {name}", flush=True)
        try:
            bb, img_size, pre = load_hub_model(name, device)
            r = shapes_eval(bb, device, img_size=img_size, pretrained=pre)
            r["cifar_probe"] = cifar_eval(bb, cifar, device, img_size=img_size, pretrained=pre)
            r.update({"model": name, "params_M": sum(p.numel() for p in bb.parameters()) / 1e6})
            rows.append(r)
            print(f"   {name}: pos_y {r['r2_pos_y']:+.3f} pos_x {r['r2_pos_x']:+.3f} scale {r['r2_scale']:+.3f} "
                  f"hue {r['r2_hue']:+.3f} bg {r['r2_bg']:+.3f} shape {r['shape_acc']:.3f} cifar {r['cifar_probe']:.3f}", flush=True)
        except Exception as e:
            print(f"   {name} FAILED: {e}", flush=True)
            rows.append({"model": name, "error": str(e)})
        torch.cuda.empty_cache()
    # our own checkpoint
    if os.path.exists(args.our_ckpt):
        print(f"== ours ({args.our_ckpt})", flush=True)
        bb, img_size, pre = load_our_vit(args.our_ckpt, device)
        r = shapes_eval(bb, device, img_size=img_size, pretrained=pre)
        r["cifar_probe"] = cifar_eval(bb, cifar, device, img_size=img_size, pretrained=pre)
        r.update({"model": "ours_v3_pilot_baseline", "params_M": sum(p.numel() for p in bb.parameters()) / 1e6})
        rows.append(r)
        print(f"   ours: pos_y {r['r2_pos_y']:+.3f} pos_x {r['r2_pos_x']:+.3f} scale {r['r2_scale']:+.3f} "
              f"cifar {r['cifar_probe']:.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
