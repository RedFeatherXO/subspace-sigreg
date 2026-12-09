"""Post-hoc diagnostics on finished checkpoints. No training; the results folders are only read.

Start only after all training runs are finished (two processes must not share the GPU):
    python -m jepa_subspace.posthoc                          # results + results_shapes
    python -m jepa_subspace.posthoc --dirs results_shapes    # one results folder only

Per run (plus untrained encoders with the same seeds as a control) it measures:
  probes      linear and MLP R2 of the shapes factors from backbone h, full z and the factor subspace
  axes        |Spearman rho| of every subspace axis with every factor, best single axis per factor
  dependence  each subspace axis predicted (MLP) from hue+bg, from all factors and from the other axes
  mirror      change of h under left-right vs up-down flips; MLP R2 of pos_x, |pos_x|, pos_y, |pos_y|
  pos-embed   left-right vs up-down symmetry of the learned positional embeddings
  domain      shapes vs CIFAR separability (linear, MLP) and spread of the subspace on CIFAR images
  ica         linear ICA on h (FastICA, 8 components): best component per factor, PCA for comparison

Outputs (folder --out, default posthoc/):
  posthoc_<dir>.json   raw numbers per run (resumable: runs already in the file are skipped)
  summary.md           mean +- std over seeds per condition
  summary.csv          all aggregated numbers
"""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

from .data import SHAPE_FACTORS, _hsv_to_rgb, cifar_to_float, normalize, render_shapes, sample_factors
from .model import Encoder

TARGETS = SHAPE_FACTORS + ["fg_R", "fg_G", "fg_B"]
CONDITION_ORDER = ["untrained", "baseline", "split_gauss", "split_uniform"]
EVAL_SEED = 1234          # same evaluation distribution as evaluate.py
FRESH_HEARTBEAT_MIN = 15  # a STATUS.json heartbeat younger than this means training is running
RUN_RE = re.compile(r"^(?P<cond>.+)_s(?P<seed>\d+)$")


# ----------------------------------------------------------------------------- safety check


def _status(path):
    st = json.load(open(path, encoding="utf-8"))
    hb = st.get("heartbeat")
    age = (dt.datetime.now() - dt.datetime.fromisoformat(hb)).total_seconds() / 60 if hb else None
    return st.get("phase"), age


def check_training_finished(dirs, force):
    """Refuse to start while any training run is active or a requested folder is not finished."""
    problems = []
    for path in glob.glob(os.path.join("*", "STATUS.json")):
        d = os.path.dirname(path)
        try:
            phase, age = _status(path)
        except (OSError, ValueError) as e:
            problems.append(f"{d}: STATUS.json unreadable ({e})")
            continue
        if phase == "done":
            continue
        if age is not None and age < FRESH_HEARTBEAT_MIN:
            problems.append(f"{d}: training is running (phase={phase}, heartbeat {age:.0f} min ago)")
        elif os.path.normpath(d) in [os.path.normpath(x) for x in dirs]:
            problems.append(f"{d}: not finished (phase={phase}, heartbeat "
                            f"{'unknown' if age is None else f'{age:.0f} min ago'})")
    if problems and not force:
        print("NOT STARTED:\n  " + "\n  ".join(problems), flush=True)
        print("Wait until every running STATUS.json says phase=done. "
              "Use --force only if you are sure that no training process uses the GPU.", flush=True)
        sys.exit(2)
    for p in problems:
        print(f"WARNING (--force): {p}", flush=True)


# ----------------------------------------------------------------------------- data and helpers


def build_eval_data(n_shapes, n_cifar, data_dir, img_size, device):
    g = torch.Generator(device=device).manual_seed(EVAL_SEED)
    factors, shape = sample_factors(n_shapes, generator=g, device=device)
    imgs = render_shapes(factors, shape, img_size)
    hue = factors[:, SHAPE_FACTORS.index("hue")]
    fg_rgb = _hsv_to_rgb(hue, torch.full_like(hue, 0.85), torch.full_like(hue, 0.95))  # as in render_shapes
    data = {"factors": factors, "shape": shape, "imgs": imgs, "targets": torch.cat([factors, fg_rgb], 1),
            "n_tr": int(0.75 * n_shapes), "cifar": None}
    path = os.path.join(data_dir, "cifar10_uint8.pt")
    if n_cifar > 0 and os.path.exists(path):
        _, _, x_test, _ = torch.load(path)
        data["cifar"] = cifar_to_float(x_test[:n_cifar].to(device))
    else:
        print(f"no CIFAR data at {path}: domain checks skipped", flush=True)
    return data


@torch.no_grad()
def embed(model, imgs, batch=1000):
    hs, zs = [], []
    for i in range(0, imgs.shape[0], batch):
        h, z = model(normalize(imgs[i:i + batch]))
        hs.append(h.float())
        zs.append(z.float())
    return torch.cat(hs), torch.cat(zs)


def standardize(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def r2_scores(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum(0)
    ss_tot = ((y_true - y_true.mean(0)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


def linear_r2(x, y, n_tr, alpha=1e-2):
    """Closed-form ridge on standardised inputs (same estimator as evaluate.py)."""
    xtr, xte = standardize(x[:n_tr], x[n_tr:])
    ytr = y[:n_tr]
    xm, ym = xtr.mean(0), ytr.mean(0)
    a = (xtr - xm).T @ (xtr - xm) / n_tr + alpha * torch.eye(x.shape[1], device=x.device)
    w = torch.linalg.solve(a, (xtr - xm).T @ (ytr - ym) / n_tr)
    return r2_scores(y[n_tr:], (xte - xm) @ w + ym)


def probe(x, n_tr, y=None, cls=None, hidden=256, steps=1500, seed=0):
    """Train on the first n_tr rows, return test R2 per target (y) or test accuracy (cls).

    hidden=0 gives a linear probe, otherwise a 2-hidden-layer MLP.
    """
    torch.manual_seed(seed)
    xtr, xte = standardize(x[:n_tr], x[n_tr:])
    if cls is None:
        mu, sd = y[:n_tr].mean(0), y[:n_tr].std(0) + 1e-6
        ytr, out_dim = (y[:n_tr] - mu) / sd, y.shape[1]
    else:
        ytr, out_dim = cls[:n_tr], int(cls.max().item()) + 1
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                  torch.nn.Linear(hidden, out_dim))
    else:
        net = torch.nn.Linear(x.shape[1], out_dim)
    net = net.to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (min(512, n_tr),), device=x.device)
            out = net(xtr[idx])
            loss = F.mse_loss(out, ytr[idx]) if cls is None else F.cross_entropy(out, ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        pred = net(xte)
        if cls is None:
            return r2_scores(y[n_tr:], pred * sd + mu)
        return (pred.argmax(1) == cls[n_tr:]).float().mean().item()


def spearman_abs(a, b):
    """|Spearman rho| matrix between the columns of a [N, A] and b [N, B]."""
    ra = a.argsort(0).argsort(0).float()
    rb = b.argsort(0).argsort(0).float()
    ra = (ra - ra.mean(0)) / (ra.std(0) + 1e-12)
    rb = (rb - rb.mean(0)) / (rb.std(0) + 1e-12)
    return ((ra.T @ rb) / (a.shape[0] - 1)).abs()


# ----------------------------------------------------------------------------- individual checks


def dependence(sub, data, steps):
    """Are the subspace axes independent, or nonlinear folds of the same few variables?"""
    n_tr, fac, shape = data["n_tr"], data["factors"], data["shape"]
    hue_bg = fac[:, [SHAPE_FACTORS.index("hue"), SHAPE_FACTORS.index("bg")]]
    all_factors = torch.cat([fac, F.one_hot(shape, int(shape.max().item()) + 1).float()], 1)
    from_hue_bg = probe(hue_bg, n_tr, y=sub, steps=steps)
    from_all = probe(all_factors, n_tr, y=sub, steps=steps)
    from_other = torch.stack([
        probe(torch.cat([sub[:, :i], sub[:, i + 1:]], 1), n_tr, y=sub[:, i:i + 1], steps=steps)[0]
        for i in range(sub.shape[1])])
    corr = torch.corrcoef(sub.T).abs()
    corr.fill_diagonal_(0)
    return {"dep_from_hue_bg": from_hue_bg.mean().item(),
            "dep_from_all_factors": from_all.mean().item(),
            "dep_from_other_axes": from_other.mean().item(),
            "dep_max_abs_corr": corr.max().item(),
            "dep_per_axis_from_hue_bg": from_hue_bg.tolist(),
            "dep_per_axis_from_other_axes": from_other.tolist()}


def mirror(model, h, data, steps, n_flip=3000):
    """Left-right vs up-down flip invariance of h, and which position information survives."""
    imgs, h0 = data["imgs"][:n_flip], h[:n_flip]
    h_lr, _ = embed(model, torch.flip(imgs, dims=[3]))
    h_ud, _ = embed(model, torch.flip(imgs, dims=[2]))
    perm = torch.randperm(h0.shape[0], generator=torch.Generator().manual_seed(1)).to(h0.device)
    base = (h0 - h0[perm]).norm(dim=1).mean()
    px = data["factors"][:, SHAPE_FACTORS.index("pos_x")]
    py = data["factors"][:, SHAPE_FACTORS.index("pos_y")]
    r2 = probe(h, data["n_tr"], y=torch.stack([px, px.abs(), py, py.abs()], 1), steps=steps).tolist()
    return {"mirror_rel_change_lr": ((h0 - h_lr).norm(dim=1).mean() / base).item(),
            "mirror_rel_change_ud": ((h0 - h_ud).norm(dim=1).mean() / base).item(),
            "mirror_r2": dict(zip(["pos_x", "abs_pos_x", "pos_y", "abs_pos_y"], r2))}


def pos_embedding_symmetry(model):
    """Antisymmetric share of the positional embeddings (random ~1.41, mirror-symmetric ~0)."""
    p = model.backbone.pos.detach()[0].float().cpu()
    side = int(round(math.sqrt(p.shape[0])))
    p = p.reshape(side, side, -1)  # [row (y), column (x), dim]
    spread = (p - p.mean((0, 1), keepdim=True)).pow(2).sum(-1).mean().sqrt()
    lr = (p - p.flip(1)).pow(2).sum(-1).mean().sqrt() / spread
    ud = (p - p.flip(0)).pow(2).sum(-1).mean().sqrt() / spread
    x_var = p.mean(0).var(0).sum()  # variation between columns
    y_var = p.mean(1).var(0).sum()  # variation between rows
    return {"posemb_lr_antisym": lr.item(), "posemb_ud_antisym": ud.item(),
            "posemb_x_over_y_variation": (x_var / y_var).item()}


def domain(model, h, z, sub_slice, data, steps):
    """Can the representation tell shapes from CIFAR? What does the subspace do with CIFAR images?"""
    if data["cifar"] is None:
        return {}
    hc, zc = embed(model, data["cifar"])
    n = min(h.shape[0], hc.shape[0])
    y = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)]).to(h.device)
    perm = torch.randperm(2 * n, generator=torch.Generator().manual_seed(0)).to(h.device)
    n_tr = int(0.75 * 2 * n)
    out = {}
    for name, a, b in (("h", h, hc), ("z", z, zc), ("sub", z[:, sub_slice], zc[:, sub_slice])):
        x = torch.cat([a[:n], b[:n]])[perm]
        out[f"domain_{name}_linear"] = probe(x, n_tr, cls=y[perm], hidden=0, steps=steps)
        out[f"domain_{name}_mlp"] = probe(x, n_tr, cls=y[perm], steps=steps)
    out["sub_std_shapes"] = z[:, sub_slice].std(0).mean().item()
    out["sub_std_cifar"] = zc[:, sub_slice].std(0).mean().item()
    return out


def _sym_decorrelate(w):
    s, u = torch.linalg.eigh(w @ w.T)
    return u @ torch.diag(s.clamp_min(1e-12).rsqrt()) @ u.T @ w


def fast_ica(x, k=8, iters=500, tol=1e-6, seed=0):
    """Minimal symmetric FastICA (logcosh) on the top-k principal components. Returns (pcs, ics)."""
    x = x.double().cpu()
    x = x - x.mean(0)
    ev, evec = torch.linalg.eigh(x.T @ x / x.shape[0])
    pcs = x @ evec[:, ev.argsort(descending=True)[:k]]
    xw = pcs / pcs.std(0)
    w = _sym_decorrelate(torch.randn(k, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    for _ in range(iters):
        g = torch.tanh(xw @ w.T)
        w_new = _sym_decorrelate(g.T @ xw / xw.shape[0] - (1 - g ** 2).mean(0)[:, None] * w)
        converged = ((w_new * w).sum(1).abs() - 1).abs().max() < tol
        w = w_new
        if converged:
            break
    return pcs, xw @ w.T


def ica_check(h, data, k=8):
    pcs, ics = fast_ica(h, k)
    t = data["targets"].double().cpu()
    return {"ica_h_best_rho2": dict(zip(TARGETS, (spearman_abs(ics, t).max(0).values ** 2).tolist())),
            "pca_h_best_rho2": dict(zip(TARGETS, (spearman_abs(pcs, t).max(0).values ** 2).tolist()))}


def analyse(model, data, cfg, steps):
    model.eval()
    sub_slice = slice(cfg["z_dim"] - cfg["fac_dim"], cfg["z_dim"])
    h, z = embed(model, data["imgs"])
    sub = z[:, sub_slice]
    t, n_tr = data["targets"], data["n_tr"]
    res = {}
    for name, rep in (("h", h), ("z", z), ("sub", sub)):
        res[f"{name}_lin_r2"] = dict(zip(TARGETS, linear_r2(rep, t, n_tr).tolist()))
        res[f"{name}_mlp_r2"] = dict(zip(TARGETS, probe(rep, n_tr, y=t, steps=steps).tolist()))
        res[f"{name}_mlp_shape_acc"] = probe(rep, n_tr, cls=data["shape"], steps=steps)
    rho = spearman_abs(sub, t)
    res["sub_spearman_abs"] = [[round(v, 3) for v in row] for row in rho.tolist()]
    res["sub_best_axis_rho2"] = dict(zip(TARGETS, (rho.max(0).values ** 2).tolist()))
    zs = (sub - sub.mean(0)) / (sub.std(0) + 1e-6)
    kurt = (zs ** 4).mean(0) - 3
    res["sub_axis_kurtosis"] = kurt.tolist()
    res["sub_kurtosis_mean"] = kurt.mean().item()
    res.update(dependence(sub, data, steps))
    res.update(mirror(model, h, data, steps))
    res.update(pos_embedding_symmetry(model))
    res.update(domain(model, h, z, sub_slice, data, steps))
    res.update(ica_check(h, data))
    return res


# ----------------------------------------------------------------------------- summary

ROWS = [
    ("Probes: backbone h (MLP R2)", None),
    ("h scale", "h_mlp_r2.scale"), ("h pos_x", "h_mlp_r2.pos_x"), ("h pos_y", "h_mlp_r2.pos_y"),
    ("h hue", "h_mlp_r2.hue"), ("h bg", "h_mlp_r2.bg"), ("h shape acc (MLP)", "h_mlp_shape_acc"),
    ("Probes: full z (MLP R2)", None),
    ("z scale", "z_mlp_r2.scale"), ("z pos_x", "z_mlp_r2.pos_x"), ("z pos_y", "z_mlp_r2.pos_y"),
    ("z hue", "z_mlp_r2.hue"), ("z bg", "z_mlp_r2.bg"), ("z shape acc (MLP)", "z_mlp_shape_acc"),
    ("Probes: factor subspace (MLP R2)", None),
    ("sub scale", "sub_mlp_r2.scale"), ("sub pos_x", "sub_mlp_r2.pos_x"), ("sub pos_y", "sub_mlp_r2.pos_y"),
    ("sub hue", "sub_mlp_r2.hue"), ("sub bg", "sub_mlp_r2.bg"), ("sub shape acc (MLP)", "sub_mlp_shape_acc"),
    ("sub hue (linear R2)", "sub_lin_r2.hue"), ("sub bg (linear R2)", "sub_lin_r2.bg"),
    ("Subspace axes: best single axis rho2", None),
    ("hue", "sub_best_axis_rho2.hue"), ("bg", "sub_best_axis_rho2.bg"),
    ("scale", "sub_best_axis_rho2.scale"), ("pos_x", "sub_best_axis_rho2.pos_x"),
    ("pos_y", "sub_best_axis_rho2.pos_y"), ("fg_R", "sub_best_axis_rho2.fg_R"),
    ("fg_G", "sub_best_axis_rho2.fg_G"), ("fg_B", "sub_best_axis_rho2.fg_B"),
    ("Dependence of subspace axes (MLP R2, mean over axes)", None),
    ("axis <- (hue, bg)", "dep_from_hue_bg"), ("axis <- all factors", "dep_from_all_factors"),
    ("axis <- other axes", "dep_from_other_axes"), ("max abs. linear corr between axes", "dep_max_abs_corr"),
    ("Mirror test on h", None),
    ("rel. change, left-right flip", "mirror_rel_change_lr"),
    ("rel. change, up-down flip", "mirror_rel_change_ud"),
    ("MLP R2 pos_x", "mirror_r2.pos_x"), ("MLP R2 abs(pos_x)", "mirror_r2.abs_pos_x"),
    ("MLP R2 pos_y", "mirror_r2.pos_y"), ("MLP R2 abs(pos_y)", "mirror_r2.abs_pos_y"),
    ("Positional embeddings (random ~1.41, symmetric ~0)", None),
    ("antisymmetry left-right", "posemb_lr_antisym"), ("antisymmetry up-down", "posemb_ud_antisym"),
    ("x / y variation", "posemb_x_over_y_variation"),
    ("Shapes vs CIFAR (accuracy, chance 0.5)", None),
    ("h linear", "domain_h_linear"), ("h MLP", "domain_h_mlp"),
    ("z linear", "domain_z_linear"), ("z MLP", "domain_z_mlp"),
    ("sub linear", "domain_sub_linear"), ("sub MLP", "domain_sub_mlp"),
    ("sub std on shapes", "sub_std_shapes"), ("sub std on CIFAR", "sub_std_cifar"),
    ("Linear ICA / PCA on h (8 components, best rho2)", None),
    ("ICA hue", "ica_h_best_rho2.hue"), ("ICA bg", "ica_h_best_rho2.bg"),
    ("ICA scale", "ica_h_best_rho2.scale"), ("ICA pos_y", "ica_h_best_rho2.pos_y"),
    ("ICA fg_R", "ica_h_best_rho2.fg_R"), ("ICA fg_G", "ica_h_best_rho2.fg_G"),
    ("ICA fg_B", "ica_h_best_rho2.fg_B"),
    ("PCA hue", "pca_h_best_rho2.hue"), ("PCA bg", "pca_h_best_rho2.bg"),
    ("PCA pos_y", "pca_h_best_rho2.pos_y"),
    ("Distribution", None),
    ("subspace excess kurtosis (mean)", "sub_kurtosis_mean"),
]

HEADER = """# Post-hoc diagnostics

Generated {time} by `jepa_subspace/posthoc.py` ({n_shapes} shapes, {n_cifar} CIFAR test images,
{steps} probe steps). Cells: mean ± std over seeds (n). Untrained = same seeds, before training.

- Probes: MLP R2 on held-out samples, <= 0 means not decodable. h = backbone, z = projector output,
  sub = factor subspace (last fac_dim dims of z).
- Best single axis rho2: squared |Spearman rho| of the best subspace axis (1 = one axis carries the factor).
- Dependence: MLP R2 of each subspace axis from (hue, bg), from all factors, from the other axes. High
  'from other axes' with low linear correlation means the axes are folds of the same variables.
- Mirror: change of h under a flip, relative to the distance between random images.
- Domain: for runs trained without CIFAR, CIFAR images are out of distribution.
"""


def _flatten(res):
    out = {}
    for k, v in res.items():
        if isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in v.items() if isinstance(vv, (int, float))})
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed":
            out[k] = v
    return out


def _mean_std(vals):
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
    return m, sd, len(vals)


def write_summary(out_dir, dirs, args):
    md = [HEADER.format(time=dt.datetime.now().isoformat(timespec="minutes"), n_shapes=args.n_shapes,
                        n_cifar=args.n_cifar, steps=args.probe_steps)]
    rows = []
    for d in dirs:
        name = os.path.basename(os.path.normpath(d))
        path = os.path.join(out_dir, f"posthoc_{name}.json")
        if not os.path.exists(path):
            continue
        results = json.load(open(path, encoding="utf-8"))
        found = {r["condition"] for r in results.values()}
        conds = [c for c in CONDITION_ORDER if c in found] + sorted(found - set(CONDITION_ORDER))
        flat = {run: _flatten(r) for run, r in results.items()}
        stats = {}
        for c in conds:
            runs = [run for run, r in results.items() if r["condition"] == c]
            for k in sorted(set().union(*(flat[run].keys() for run in runs))):
                vals = [flat[run][k] for run in runs if k in flat[run] and math.isfinite(flat[run][k])]
                if vals:
                    stats[(c, k)] = _mean_std(vals)
                    rows.append([name, c, k, *stats[(c, k)]])
        md += [f"## {name}", "", "| metric | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for label, key in ROWS:
            if key is None:
                md.append(f"| **{label}** |" + " |" * len(conds))
                continue
            cells = [f"{stats[(c, key)][0]:.2f} ± {stats[(c, key)][1]:.2f} ({stats[(c, key)][2]})"
                     if (c, key) in stats else "–" for c in conds]
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_dir, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["results_dir", "condition", "metric", "mean", "std", "n"])
        w.writerows(rows)


# ----------------------------------------------------------------------------- main


def find_runs(d, include_unfinished):
    runs = []
    for sub in sorted(os.listdir(d)):
        m, p = RUN_RE.match(sub), os.path.join(d, sub)
        if not m or not os.path.isfile(os.path.join(p, "ckpt.pt")):
            continue
        if not include_unfinished and not os.path.exists(os.path.join(p, "results.json")):
            print(f"skip {p}: no results.json (run not finished)", flush=True)
            continue
        runs.append((sub, m["cond"], int(m["seed"])))
    return runs


def main():
    ap = argparse.ArgumentParser(description="Post-hoc diagnostics on finished checkpoints.")
    ap.add_argument("--dirs", nargs="+", default=["results", "results_shapes"])
    ap.add_argument("--out", default="posthoc")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-shapes", type=int, default=10000)
    ap.add_argument("--n-cifar", type=int, default=3000)
    ap.add_argument("--probe-steps", type=int, default=1500)
    ap.add_argument("--only", nargs="*", default=None, help="only runs whose name contains one of these")
    ap.add_argument("--include-unfinished", action="store_true", help="also runs without results.json")
    ap.add_argument("--force", action="store_true", help="skip the check that no training is running")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    dirs = [d for d in args.dirs if os.path.isfile(os.path.join(d, "config.json"))]
    for d in set(args.dirs) - set(dirs):
        print(f"skip {d}: folder or config.json missing", flush=True)
    check_training_finished(dirs, args.force)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}", flush=True)
    os.makedirs(args.out, exist_ok=True)

    eval_cache, untrained_cache = {}, {}
    t_start = time.time()
    for d in dirs:
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        name = os.path.basename(os.path.normpath(d))
        out_path = os.path.join(args.out, f"posthoc_{name}.json")
        results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
        key = (cfg["img_size"], args.n_shapes, args.n_cifar)
        if key not in eval_cache:
            eval_cache[key] = build_eval_data(args.n_shapes, args.n_cifar, args.data, cfg["img_size"], device)
        data = eval_cache[key]
        sig = json.dumps([cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"], key], sort_keys=True)
        runs = [(f"untrained_s{s}", "untrained", s) for s in cfg["seeds"]] + find_runs(d, args.include_unfinished)
        if args.only:
            runs = [r for r in runs if any(o in r[0] for o in args.only)]
        for run, cond, seed in runs:
            if run in results:
                continue
            t0 = time.time()
            if cond == "untrained" and (sig, seed) in untrained_cache:
                res = untrained_cache[(sig, seed)]
            else:
                torch.manual_seed(seed)  # same initial weights as train_run for this seed
                model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"]).to(device)
                if cond != "untrained":
                    ck = torch.load(os.path.join(d, run, "ckpt.pt"), map_location=device)
                    model.load_state_dict(ck["model"])
                res = analyse(model, data, cfg, args.probe_steps)
                if cond == "untrained":
                    untrained_cache[(sig, seed)] = res
            results[run] = dict(res, condition=cond, seed=seed)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)
            print(f"{name}/{run}: {time.time() - t0:.0f} s", flush=True)
    write_summary(args.out, dirs, args)
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {os.path.join(args.out, 'summary.md')}", flush=True)


if __name__ == "__main__":
    main()
