"""Run the full grid (conditions x seeds), write STATUS.json for monitoring, then the report.

Usage:
  python -m jepa_subspace.run_all --preset gpu --benchmark      # measure speed, suggest steps
  python -m jepa_subspace.run_all --preset gpu --steps 10000    # full experiment
  python -m jepa_subspace.run_all --preset smoke --fake-cifar   # quick code check
"""
import argparse
import copy
import datetime as dt
import json
import os
import time
import traceback

import torch

from .data import load_cifar
from .train import CONDITIONS, train_run, make_batch
from .model import Encoder
from .report import write_report

BASE = {
    "img_size": 32,
    "vit": {"img_size": 32, "patch": 4, "dim": 192, "depth": 6, "heads": 3},
    "proj_hidden": 512,
    "z_dim": 64,
    "fac_dim": 6,
    "batch_per_domain": 128,
    "n_views": 4,
    "steps": 10000,
    "warmup_steps": 500,
    "lr": 5e-4,
    "weight_decay": 0.05,
    "lam": 0.05,
    "sigreg_dirs": 256,
    "fac_weight": 1.0,
    "indep_weight": 1.0,
    "log_every": 50,
    "ckpt_every": 500,
    "eval_cifar_train": 50000,
    "eval_cifar_test": 10000,
    "eval_shapes": 20000,
    "seeds": [0, 1, 2],
}

PRESETS = {
    "gpu": {},
    # run 3: shapes only, views = same scene with slightly moved factors, linear 5-dim factor head
    "v3": {"shapes_only": True, "views": "jitter", "jitter_step": 0.05, "pixel_noise": 0.03,
           "fac_dim": 5, "fac_head": True, "shuffle_indep": True, "seeds": [0, 1, 2, 3, 4],
           "conditions": ["baseline", "split_free", "split_gauss", "split_uniform"]},
    "v3_smoke": {"shapes_only": True, "views": "jitter", "jitter_step": 0.05, "pixel_noise": 0.03,
                 "fac_dim": 5, "fac_head": True, "shuffle_indep": True, "seeds": [0],
                 "conditions": ["baseline", "split_free", "split_gauss", "split_uniform"],
                 "vit": {"img_size": 32, "patch": 4, "dim": 64, "depth": 2, "heads": 2},
                 "proj_hidden": 128, "batch_per_domain": 32, "n_views": 2, "steps": 20, "warmup_steps": 5,
                 "log_every": 5, "ckpt_every": 10, "eval_shapes": 1500},
    "smoke": {
        "vit": {"img_size": 32, "patch": 4, "dim": 64, "depth": 2, "heads": 2},
        "proj_hidden": 128, "batch_per_domain": 32, "n_views": 2, "steps": 20, "warmup_steps": 5,
        "log_every": 5, "ckpt_every": 10, "eval_cifar_train": 1000, "eval_cifar_test": 300,
        "eval_shapes": 1500, "seeds": [0],
    },
    # scale run (20:00 cron 28d1659b): ViT-S/16 on CIFAR-10 upscaled to 96px (224px needs ImageNet)
    "scale": {"vit": {"img_size": 96, "patch": 16, "dim": 384, "depth": 12, "heads": 6},
              "proj_hidden": 768, "z_dim": 128, "fac_dim": 6, "fac_head": True,
              "batch_per_domain": 64, "n_views": 2, "steps": 4000, "warmup_steps": 400,
              "lr": 3e-4, "lam": 0.05, "cifar_up": 96,
              "eval_cifar_train": 10000, "eval_cifar_test": 2000, "eval_shapes": 8000,
              "seeds": [0, 1], "conditions": ["baseline", "split_uniform"]},
    "cpu_pilot": {
        "vit": {"img_size": 32, "patch": 4, "dim": 96, "depth": 4, "heads": 3},
        "proj_hidden": 256, "batch_per_domain": 64, "n_views": 2, "steps": 1500, "warmup_steps": 100,
        "log_every": 25, "ckpt_every": 250, "eval_cifar_train": 10000, "eval_cifar_test": 2000,
        "eval_shapes": 6000, "seeds": [0, 1],
    },
}


class Status:
    def __init__(self, path, total_runs, steps):
        self.path, self.total_runs, self.steps = path, total_runs, steps
        self.state = {"phase": "starting", "run_index": 0, "total_runs": total_runs, "errors": []}
        self.run_started = time.time()
        self.finished_minutes = []

    def update(self, **kw):
        self.state.update(kw)
        sps = self.state.get("sec_per_step")
        if sps and "step" in self.state:
            left_run = (self.steps - self.state["step"]) * sps / 60
            runs_left = self.total_runs - self.state["run_index"]
            per_run = (sum(self.finished_minutes) / len(self.finished_minutes)
                       if self.finished_minutes else self.steps * sps / 60 + 3)
            self.state["eta_run_min"] = round(left_run, 1)
            self.state["eta_all_min"] = round(left_run + runs_left * per_run, 1)
        self.state["heartbeat"] = dt.datetime.now().isoformat(timespec="seconds")
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.path)


def build_cfg(preset, steps=None):
    cfg = copy.deepcopy(BASE)
    cfg.update(copy.deepcopy(PRESETS[preset]))
    cfg["img_size"] = cfg["vit"]["img_size"]
    if steps:
        cfg["steps"] = steps
        cfg["warmup_steps"] = min(cfg["warmup_steps"], max(1, steps // 10))
    return cfg


def benchmark(cfg, cifar, device, n=60):
    head = cfg["fac_dim"] if cfg.get("fac_head") else 0
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], head).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    from .losses import prediction_loss, sigreg
    for i in range(n):
        if i == 10:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
        x, _ = make_batch(cifar, cfg, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False)):
            _, z = model(x)
        z = z.float()
        zv = z.view(cfg["n_views"], -1, cfg["z_dim"])
        loss = prediction_loss(zv) + sum(sigreg(v) for v in zv)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sps = (time.time() - t) / (n - 10)
    runs = len(cfg["seeds"]) * len(CONDITIONS)
    print(f"sec/step: {sps:.3f}")
    for hours in (4, 5, 6):
        steps = int((hours * 3600 / runs - 240) / sps)  # ~4 min eval per run
        print(f"budget {hours} h for {runs} runs -> --steps {max(steps, 100)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="gpu", choices=list(PRESETS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--fake-cifar", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--shapes-only", action="store_true", help="train on shapes only (no CIFAR)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the encoder forward pass")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--jitter-step", type=float, default=None, help="override jitter_step of the v3 presets")
    ap.add_argument("--ckpt-every", type=int, default=None, help="override ckpt_every (Sprosse-2 Checkpoint-Leiter)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"device: {device} ({name})")
    cfg = build_cfg(args.preset, args.steps)
    cfg["amp"] = args.amp
    cfg["shapes_only"] = args.shapes_only or cfg.get("shapes_only", False)
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.jitter_step is not None:
        cfg["jitter_step"] = args.jitter_step
    if args.ckpt_every is not None:
        cfg["ckpt_every"] = args.ckpt_every
    conditions = args.conditions or cfg.get("conditions") or [c for c in CONDITIONS if c != "split_free"]
    cifar = None if cfg["shapes_only"] else load_cifar(args.data, device, fake=args.fake_cifar)

    if args.benchmark:
        benchmark(cfg, cifar, device)
        return

    os.makedirs(args.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    grid = [(c, s) for s in cfg["seeds"] for c in conditions]  # seed-major: early partial results
    status = Status(os.path.join(args.out, "STATUS.json"), len(grid), cfg["steps"])
    status.update(phase="starting", device=name, preset=args.preset, steps=cfg["steps"])

    for i, (cond, seed) in enumerate(grid):
        run = f"{cond}_s{seed}"
        status.update(phase="training", run=run, run_index=i, step=0, sec_per_step=None)
        t = time.time()
        try:
            train_run(cfg, cond, seed, os.path.join(args.out, run), cifar, device,
                      status_cb=lambda **kw: status.update(**kw))
            status.finished_minutes.append((time.time() - t) / 60)
        except Exception as e:  # keep going with the next run
            tb = traceback.format_exc()
            with open(os.path.join(args.out, "errors.log"), "a") as f:
                f.write(f"--- {run} {dt.datetime.now().isoformat()}\n{tb}\n")
            status.state["errors"].append(f"{run}: {type(e).__name__}: {e}")
            status.update(phase="error_continuing")
        try:
            write_report(args.out)
        except Exception:
            pass
    write_report(args.out)
    status.update(phase="done", run_index=len(grid))
    print("done")


if __name__ == "__main__":
    main()
