"""Evaluation: CIFAR linear probe, shapes factor recovery (R2, DCI, MIG), distribution stats."""
import math
import torch
import torch.nn.functional as F

from .data import (SHAPE_FACTORS, NUM_SHAPE_CLASSES, sample_factors, render_shapes,
                   cifar_to_float, normalize)


@torch.no_grad()
def embed(model, images_fn, n, batch=1024):
    hs, zs = [], []
    for i in range(0, n, batch):
        x = images_fn(i, min(n, i + batch))
        h, z = model(normalize(x))
        hs.append(h.float())
        zs.append(z.float())
    return torch.cat(hs), torch.cat(zs)


def _standardize(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def linear_classifier_acc(xtr, ytr, xte, yte, n_classes, epochs=30, lr=1e-2, wd=1e-4, batch=1024):
    xtr, xte = _standardize(xtr, xte)
    with torch.enable_grad():
        clf = torch.nn.Linear(xtr.shape[1], n_classes).to(xtr.device)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = xtr.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=xtr.device)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                loss = F.cross_entropy(clf(xtr[idx]), ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
    with torch.no_grad():
        return (clf(xte).argmax(1) == yte).float().mean().item()


def ridge_fit(x, y, alpha=1e-2):
    """Closed-form ridge with bias. x [N, D], y [N, K]. Returns weights [D, K], bias [K]."""
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    d = x.shape[1]
    a = xc.T @ xc / x.shape[0] + alpha * torch.eye(d, device=x.device)
    w = torch.linalg.solve(a, xc.T @ yc / x.shape[0])
    return w, ym - xm @ w


def r2_scores(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum(0)
    ss_tot = ((y_true - y_true.mean(0)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


def dci(importance, eps=1e-12):
    """Disentanglement / completeness from a non-negative importance matrix R [D codes, K factors]."""
    r = importance.clamp_min(0) + eps
    d_codes, k = r.shape
    p_row = r / r.sum(1, keepdim=True)
    h_row = -(p_row * p_row.log()).sum(1) / math.log(k)
    rho = r.sum(1) / r.sum()
    disent = ((1 - h_row) * rho).sum().item()
    p_col = r / r.sum(0, keepdim=True)
    h_col = -(p_col * p_col.log()).sum(0) / math.log(d_codes)
    compl = (1 - h_col).mean().item()
    return disent, compl


def _discretize_quantile(x, bins):
    q = torch.quantile(x, torch.linspace(0, 1, bins + 1, device=x.device)[1:-1].to(x.dtype), dim=0)
    return torch.stack([torch.bucketize(x[:, j].contiguous(), q[:, j].contiguous())
                        for j in range(x.shape[1])], 1)


def mig(z, factors, bins=20):
    zd = _discretize_quantile(z, bins)
    fd = _discretize_quantile(factors, bins)
    n = z.shape[0]
    mi = torch.zeros(z.shape[1], factors.shape[1], device=z.device)
    for i in range(z.shape[1]):
        for k in range(factors.shape[1]):
            joint = torch.zeros(bins, bins, device=z.device)
            joint.index_put_((zd[:, i], fd[:, k]), torch.ones(n, device=z.device), accumulate=True)
            pj = joint / n
            pz, pf = pj.sum(1, keepdim=True), pj.sum(0, keepdim=True)
            nz = pj > 0
            mi[i, k] = (pj[nz] * (pj[nz] / (pz @ pf)[nz]).log()).sum()
    h_f = torch.stack([_entropy(fd[:, k], bins) for k in range(factors.shape[1])])
    top2 = mi.topk(2, dim=0).values
    return ((top2[0] - top2[1]) / h_f).mean().item()


def _entropy(labels, bins):
    p = torch.bincount(labels, minlength=bins).float()
    p = p / p.sum()
    p = p[p > 0]
    return -(p * p.log()).sum()


def effective_rank(z):
    zc = z - z.mean(0)
    ev = torch.linalg.eigvalsh(zc.T @ zc / z.shape[0]).clamp_min(0)
    p = ev / ev.sum()
    p = p[p > 0]
    return math.exp(-(p * p.log()).sum().item())


def mean_excess_kurtosis(z):
    zs = (z - z.mean(0)) / (z.std(0) + 1e-6)
    return ((zs ** 4).mean(0) - 3).mean().item()


def mlp_r2(ztr, ftr, zte, fte, epochs=200, hidden=128, lr=3e-3, batch=1024):
    """Non-linear probe: small MLP regressing all factors at once. Returns per-factor R2."""
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ytr = (ftr - mu) / sd
    with torch.enable_grad():
        net = torch.nn.Sequential(torch.nn.Linear(ztr.shape[1], hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, ftr.shape[1])).to(ztr.device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = ztr.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=ztr.device)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                loss = F.mse_loss(net(ztr[idx]), ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
    with torch.no_grad():
        pred = net(zte) * sd + mu
    return r2_scores(fte, pred)


def abs_corr(z, f):
    zc = (z - z.mean(0)) / (z.std(0) + 1e-6)
    fc = (f - f.mean(0)) / (f.std(0) + 1e-6)
    return (zc.T @ fc / z.shape[0]).abs()  # [axes, factors]


def mcc(z, f):
    """Mean |corr| after the best one-to-one matching of axes to factors (permutation search)."""
    import itertools
    c = abs_corr(z, f).cpu()
    a, k = c.shape
    if a >= k:
        best = max(sum(c[p[j], j].item() for j in range(k)) for p in itertools.permutations(range(a), k))
        return best / k
    best = max(sum(c[i, p[i]].item() for i in range(a)) for p in itertools.permutations(range(k), a))
    return best / a


def dep_from_others(z, epochs=100, hidden=64, batch=1024):
    """Mean R2 of predicting each axis from all other axes with a small MLP. High = folded/dependent."""
    n_tr = int(0.75 * z.shape[0])
    out = []
    for i in range(z.shape[1]):
        x = torch.cat([z[:, :i], z[:, i + 1:]], 1)
        y = z[:, i:i + 1]
        out.append(mlp_r2(x[:n_tr], y[:n_tr], x[n_tr:], y[n_tr:], epochs=epochs, hidden=hidden).item())
    return sum(out) / len(out)


def factor_metrics(z, factors, shape, prefix):
    n = z.shape[0]
    n_tr = int(0.75 * n)
    ztr, zte = _standardize(z[:n_tr], z[n_tr:])
    ftr, fte = factors[:n_tr], factors[n_tr:]
    w, b = ridge_fit(ztr, ftr)
    r2 = r2_scores(fte, zte @ w + b)
    # importance: |weight| scaled by factor std so factors are comparable
    importance = (w.abs() * 1.0 / (ftr.std(0) + 1e-6))
    d_score, c_score = dci(importance)
    out = {f"{prefix}r2_mean": r2.mean().item(), f"{prefix}dci_d": d_score, f"{prefix}dci_c": c_score,
           f"{prefix}mig": mig(z, factors)}
    for name, v in zip(SHAPE_FACTORS, r2.tolist()):
        out[f"{prefix}r2_{name}"] = v
    r2n = mlp_r2(ztr, ftr, zte, fte)
    out[f"{prefix}mlp_r2_mean"] = r2n.mean().item()
    for name, v in zip(SHAPE_FACTORS, r2n.tolist()):
        out[f"{prefix}mlp_r2_{name}"] = v
    out[f"{prefix}shape_acc"] = linear_classifier_acc(z[:n_tr], shape[:n_tr], z[n_tr:], shape[n_tr:],
                                                      NUM_SHAPE_CLASSES, epochs=20)
    return out


@torch.no_grad()
def evaluate(model, cfg, cifar, device):
    model.eval()
    res = {}
    z_dim, fac_dim = cfg["z_dim"], cfg["fac_dim"]
    size = cfg["img_size"]

    # --- CIFAR linear probe on backbone features and on z
    if cifar is not None:
        res.update(_cifar_metrics(model, cfg, cifar))

    # --- shapes factor recovery
    g = torch.Generator(device=device).manual_seed(1234)
    n_s = cfg["eval_shapes"]
    factors, shape = sample_factors(n_s, generator=g, device=device)
    hs, zs = embed(model, lambda a, b: render_shapes(factors[a:b], shape[a:b], size), n_s)
    res.update(factor_metrics(zs, factors, shape, "shapes_full_"))
    # what the backbone itself knows (before the projector can throw it away)
    n_tr = int(0.75 * n_s)
    htr, hte = _standardize(hs[:n_tr], hs[n_tr:])
    for name, v in zip(SHAPE_FACTORS, mlp_r2(htr, factors[:n_tr], hte, factors[n_tr:]).tolist()):
        res[f"h_mlp_r2_{name}"] = v
    res["h_shape_acc"] = linear_classifier_acc(hs[:n_tr], shape[:n_tr], hs[n_tr:], shape[n_tr:],
                                               NUM_SHAPE_CLASSES, epochs=20)
    res["shapes_full_best_axis"] = abs_corr(zs, factors).max(0).values.mean().item()
    res["shapes_eff_rank_z"] = effective_rank(zs)
    sub = zs[:, z_dim - fac_dim:]
    res.update(factor_metrics(sub, factors, shape, "shapes_sub_"))
    res["shapes_sub_kurtosis"] = mean_excess_kurtosis(sub)
    res["shapes_sub_mcc"] = mcc(sub, factors)
    res["shapes_sub_dep_others"] = dep_from_others(sub)
    # diagnostic: correlation of each subspace axis with each factor (rows = axes, cols = SHAPE_FACTORS)
    zs_n = (sub - sub.mean(0)) / (sub.std(0) + 1e-6)
    f_n = (factors - factors.mean(0)) / (factors.std(0) + 1e-6)
    res["shapes_sub_corr_matrix"] = [[round(v, 3) for v in row] for row in (zs_n.T @ f_n / n_s).tolist()]
    res["shapes_iso_kurtosis"] = mean_excess_kurtosis(zs[:, :z_dim - fac_dim])
    model.train()
    return res


def _cifar_metrics(model, cfg, cifar):
    res = {}
    n_tr = min(cfg["eval_cifar_train"], cifar["x_train"].shape[0])
    n_te = min(cfg["eval_cifar_test"], cifar["x_test"].shape[0])
    up = cfg.get("cifar_up")

    def cf(x):
        x = cifar_to_float(x)
        if up and x.shape[-1] != up:
            x = torch.nn.functional.interpolate(x, size=(up, up), mode="bilinear", align_corners=False)
        return x

    htr, ztr = embed(model, lambda a, b: cf(cifar["x_train"][a:b]), n_tr)
    hte, zte = embed(model, lambda a, b: cf(cifar["x_test"][a:b]), n_te)
    ytr, yte = cifar["y_train"][:n_tr], cifar["y_test"][:n_te]
    res["cifar_probe_h"] = linear_classifier_acc(htr, ytr, hte, yte, 10)
    res["cifar_probe_z"] = linear_classifier_acc(ztr, ytr, zte, yte, 10)
    res["cifar_eff_rank_z"] = effective_rank(zte)
    return res
