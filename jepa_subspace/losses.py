"""LeJEPA-style losses.

- prediction loss: every view's embedding should match the centre of the global views
- SIGReg: sliced Epps-Pulley test of z against an isotropic standard Gaussian
- axis-wise Epps-Pulley test against a chosen 1D marginal (uniform / gaussian / laplace)
  plus independence penalties, used for the factorised subspace
"""
import math
import torch

SQRT3 = math.sqrt(3.0)


def target_cf(name, t):
    """Characteristic function of a zero-mean, unit-variance 1D distribution."""
    if name == "gaussian":
        return torch.exp(-0.5 * t ** 2)
    if name == "uniform":  # U(-sqrt3, sqrt3)
        return torch.sinc(SQRT3 * t / math.pi)
    if name == "laplace":  # b = 1/sqrt(2)
        return 1.0 / (1.0 + 0.5 * t ** 2)
    raise ValueError(name)


def epps_pulley(x, dist="gaussian", t_max=4.0, n_t=17):
    """Epps-Pulley style distance between empirical CF of columns of x [N, M] and the target CF.

    Returns the mean statistic over the M columns.
    """
    t = torch.linspace(0.0, t_max, n_t, device=x.device, dtype=x.dtype)
    xt = x.unsqueeze(-1) * t  # [N, M, T]
    cos_m = torch.cos(xt).mean(0)
    sin_m = torch.sin(xt).mean(0)
    err = (cos_m - target_cf(dist, t)) ** 2 + sin_m ** 2  # [M, T]
    w = torch.exp(-0.5 * t ** 2)
    stat = torch.trapezoid(err * w, t, dim=-1) * x.shape[0]  # scaled by N like the EP test statistic
    return stat.mean()


def sigreg(z, n_dirs=256):
    """Sketched isotropic Gaussian regularisation: test random 1D projections against N(0,1)."""
    d = z.shape[1]
    a = torch.randn(d, n_dirs, device=z.device, dtype=z.dtype)
    a = a / a.norm(dim=0, keepdim=True)
    return epps_pulley(z @ a, "gaussian")


def axis_reg(z, dist):
    """Axis-aligned marginal test. Random directions would hide non-Gaussian axes (CLT)."""
    return epps_pulley(z, dist)


def independence_reg(z, eps=1e-5):
    """Off-diagonal correlations of z and of z^2 (cheap linear + second-order dependence check)."""
    zs = (z - z.mean(0)) / (z.std(0) + eps)
    n, d = zs.shape
    off = ~torch.eye(d, dtype=torch.bool, device=z.device)
    c = (zs.T @ zs) / n
    q = zs ** 2
    q = (q - q.mean(0)) / (q.std(0) + eps)
    cq = (q.T @ q) / n
    return (c[off] ** 2).mean() + (cq[off] ** 2).mean()


def shuffle_independence_reg(z, n_dirs=64, t_max=4.0, n_t=17, eps=1e-5):
    """Compare the joint distribution of z with a column-wise shuffled copy (= product of marginals).

    If the axes are independent, shuffling each column separately changes nothing. Folded axes
    (one factor spread over several axes as zig-zags) lie on curves and look very different from
    their shuffled version along random projections. Gradient flows through both copies.
    """
    zs = (z - z.mean(0)) / (z.std(0) + eps)
    n, d = zs.shape
    idx = torch.argsort(torch.rand(n, d, device=z.device), dim=0)
    zp = torch.gather(zs, 0, idx)
    a = torch.randn(d, n_dirs, device=z.device, dtype=z.dtype)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(0.0, t_max, n_t, device=z.device, dtype=z.dtype)
    p, q = (zs @ a).unsqueeze(-1) * t, (zp @ a).unsqueeze(-1) * t
    err = (torch.cos(p).mean(0) - torch.cos(q).mean(0)) ** 2 + (torch.sin(p).mean(0) - torch.sin(q).mean(0)) ** 2
    w = torch.exp(-0.5 * t ** 2)
    return (torch.trapezoid(err * w, t, dim=-1) * n).mean()


def prediction_loss(z_views, n_global=2):
    """z_views: [V, N, D]. Views predict the mean embedding of the global views."""
    centre = z_views[:n_global].mean(0)
    return ((z_views - centre) ** 2).mean()  # mean over dims as in LeJEPA (sum made it D x too strong)
