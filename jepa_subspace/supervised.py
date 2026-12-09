"""Upper bound: can this backbone learn the shape factors at all when it is told the answers?

Trains the same ViT backbone + a linear head directly on the true factors (regression) and the shape
class (classification). If position cannot be learned here, no self-supervised loss will get it
either and the architecture (e.g. mean pooling, patch size) is the bottleneck.

Usage: python -m jepa_subspace.supervised --steps 3000 --out supervised_upper_bound.json
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from .data import SHAPE_FACTORS, NUM_SHAPE_CLASSES, sample_factors, render_shapes, normalize
from .model import ViT
from .run_all import BASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--small", action="store_true", help="tiny model for a CPU smoke test")
    ap.add_argument("--out", default="supervised_upper_bound.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vit = dict(BASE["vit"]) if not args.small else {"img_size": 32, "patch": 4, "dim": 64, "depth": 2, "heads": 2}
    torch.manual_seed(0)
    net = ViT(**vit).to(device)
    head = torch.nn.Linear(net.dim, len(SHAPE_FACTORS) + NUM_SHAPE_CLASSES).to(device)
    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=args.steps, pct_start=0.1)

    lo = torch.tensor([0.18, -0.45, -0.45, 0.0, 0.0], device=device)
    hi = torch.tensor([0.38, 0.45, 0.45, 0.8, 0.45], device=device)
    t0 = time.time()
    for step in range(args.steps):
        f, shp = sample_factors(args.batch, device=device)
        x = normalize(render_shapes(f, shp, 32))
        out = head(net(x))
        target = (f - lo) / (hi - lo) * 2 - 1
        loss = F.mse_loss(out[:, :len(SHAPE_FACTORS)], target) + F.cross_entropy(out[:, len(SHAPE_FACTORS):], shp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(f"step {step + 1}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)

    net.eval()
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(1234)
        f, shp = sample_factors(4000, generator=g, device=device)
        out = head(net(normalize(render_shapes(f, shp, 32))))
        target = (f - lo) / (hi - lo) * 2 - 1
        pred = out[:, :len(SHAPE_FACTORS)]
        r2 = 1 - ((pred - target) ** 2).sum(0) / ((target - target.mean(0)) ** 2).sum(0)
        acc = (out[:, len(SHAPE_FACTORS):].argmax(1) == shp).float().mean().item()
    res = {f"r2_{k}": v for k, v in zip(SHAPE_FACTORS, r2.tolist())}
    res["shape_acc"] = acc
    res["minutes"] = (time.time() - t0) / 60
    print(json.dumps(res, indent=2))
    json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
