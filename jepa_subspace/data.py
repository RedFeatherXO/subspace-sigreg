"""Data sources and augmentations.

Shapes: procedurally rendered images with known, independent, uniformly sampled factors.
CIFAR-10: general natural images (needs a one-time download via torchvision).
"""
import math
import torch
import torch.nn.functional as F

# Continuous factors of the shapes dataset, all sampled uniformly and independently.
SHAPE_FACTORS = ["scale", "pos_x", "pos_y", "hue", "bg"]
FACTOR_RANGES = {
    "scale": (0.18, 0.38),
    "pos_x": (-0.45, 0.45),
    "pos_y": (-0.45, 0.45),
    "hue": (0.0, 0.8),  # limited range so hue is not circular
    "bg": (0.0, 0.45),
}
NUM_SHAPE_CLASSES = 3  # circle, square, triangle


def sample_factors(n, generator=None, device="cpu"):
    """Return (continuous factors [n, 5] in physical units, shape class [n])."""
    u = torch.rand(n, len(SHAPE_FACTORS), generator=generator, device=device)
    lo = torch.tensor([FACTOR_RANGES[k][0] for k in SHAPE_FACTORS], device=device)
    hi = torch.tensor([FACTOR_RANGES[k][1] for k in SHAPE_FACTORS], device=device)
    factors = lo + u * (hi - lo)
    shape = torch.randint(0, NUM_SHAPE_CLASSES, (n,), generator=generator, device=device)
    return factors, shape


def _hsv_to_rgb(h, s, v):
    """Vectorised HSV -> RGB, all inputs [n]."""
    h6 = h * 6.0
    k = lambda n: torch.remainder(n + h6, 6.0)  # noqa: E731
    f = lambda n: v - v * s * torch.clamp(torch.minimum(k(n), 4.0 - k(n)), 0.0, 1.0)  # noqa: E731
    return torch.stack([f(5.0), f(3.0), f(1.0)], dim=1)


def render_shapes(factors, shape, size=32):
    """Render images [n, 3, size, size] in [0, 1] from factors."""
    n = factors.shape[0]
    device = factors.device
    scale, px, py, hue, bg = [factors[:, i] for i in range(5)]
    lin = torch.linspace(-1.0, 1.0, size, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    u = xx[None] - px[:, None, None]
    v = yy[None] - py[:, None, None]
    s = scale[:, None, None]

    circle = (u ** 2 + v ** 2) < s ** 2
    square = torch.maximum(u.abs(), v.abs()) < 0.85 * s
    # Upright equilateral-ish triangle via three half-planes.
    tri = (v < 0.6 * s) & (v > -1.1 * s + 1.75 * u.abs())

    mask = torch.where(shape[:, None, None] == 0, circle,
                       torch.where(shape[:, None, None] == 1, square, tri)).float()

    color = _hsv_to_rgb(hue, torch.full_like(hue, 0.85), torch.full_like(hue, 0.95))
    fg = color[:, :, None, None]
    background = bg[:, None, None, None].expand(n, 3, 1, 1)
    img = mask[:, None] * fg + (1.0 - mask[:, None]) * background
    return img


def _laplace(shape, b, device):
    u = torch.rand(shape, device=device) - 0.5
    return -b * torch.sign(u) * torch.log1p(-2 * u.abs() + 1e-7)


def jitter_factors(factors, rel_step):
    """Move every factor by a Laplace step (scale = rel_step x factor range), reflected at the borders.

    Most steps are tiny, a few are larger: between two views usually only one or two factors change
    noticeably. Reflection keeps the uniform factor distribution stationary.
    """
    lo = torch.tensor([FACTOR_RANGES[k][0] for k in SHAPE_FACTORS], device=factors.device)
    hi = torch.tensor([FACTOR_RANGES[k][1] for k in SHAPE_FACTORS], device=factors.device)
    x = factors + _laplace(factors.shape, 1.0, factors.device) * rel_step * (hi - lo)
    r = torch.remainder((x - lo) / (hi - lo), 2.0)
    r = torch.where(r > 1, 2 - r, r)
    return lo + r * (hi - lo)


def shapes_batch(n, size, device, generator=None):
    factors, shape = sample_factors(n, generator=generator, device=device)
    return render_shapes(factors, shape, size), factors, shape


# ----------------------------------------------------------------------------- CIFAR

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load_cifar(root, device, fake=False):
    """Return dict with uint8 tensors on device: x_train, y_train, x_test, y_test."""
    if fake:  # random stand-in, only for smoke tests without network
        g = torch.Generator().manual_seed(0)
        return {
            "x_train": torch.randint(0, 256, (2000, 3, 32, 32), generator=g, dtype=torch.uint8).to(device),
            "y_train": torch.randint(0, 10, (2000,), generator=g).to(device),
            "x_test": torch.randint(0, 256, (500, 3, 32, 32), generator=g, dtype=torch.uint8).to(device),
            "y_test": torch.randint(0, 10, (500,), generator=g).to(device),
        }
    xtr, ytr, xte, yte = _cifar_arrays(root)
    return {"x_train": xtr.to(device), "y_train": ytr.to(device),
            "x_test": xte.to(device), "y_test": yte.to(device)}


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def _cifar_arrays(root):
    """Download + unpickle CIFAR-10 without torchvision; cached as a .pt file."""
    import os
    import pickle
    import tarfile
    import urllib.request
    import numpy as np

    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, "cifar10_uint8.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    tgz = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.exists(tgz):
        print("downloading CIFAR-10 ...")
        urllib.request.urlretrieve(CIFAR_URL, tgz + ".part")
        os.replace(tgz + ".part", tgz)
    xs, ys = {}, {}
    with tarfile.open(tgz) as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            if base.startswith("data_batch_") or base == "test_batch":
                d = pickle.load(tar.extractfile(m), encoding="bytes")
                xs[base] = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
                ys[base] = np.asarray(d[b"labels"], dtype=np.int64)
    train_keys = sorted(k for k in xs if k.startswith("data_batch_"))
    out = (torch.from_numpy(np.concatenate([xs[k] for k in train_keys])),
           torch.from_numpy(np.concatenate([ys[k] for k in train_keys])),
           torch.from_numpy(xs["test_batch"]), torch.from_numpy(ys["test_batch"]))
    torch.save(out, cache)
    return out


def cifar_to_float(x_uint8):
    return x_uint8.float() / 255.0


# ----------------------------------------------------------------------------- augmentations


def normalize(x):
    """Per-channel normalisation shared by both domains."""
    return (x - CIFAR_MEAN.to(x.device)) / CIFAR_STD.to(x.device)


def aug_natural(x):
    """SimCLR-style views for natural images: random resized crop, flip, colour jitter, grayscale."""
    n, _, h, w = x.shape
    device = x.device
    scale = torch.empty(n, device=device).uniform_(0.35, 1.0)
    side = scale.sqrt()
    tx = (torch.rand(n, device=device) * 2 - 1) * (1 - side)
    ty = (torch.rand(n, device=device) * 2 - 1) * (1 - side)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = side * flip
    theta[:, 1, 1] = side
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (n, 3, h, w), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    apply = (torch.rand(n, 1, 1, 1, device=device) < 0.8).float()
    b = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    c = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    s = 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.4
    gray = x.mean(1, keepdim=True)
    xj = x * b
    xj = (xj - xj.mean((1, 2, 3), keepdim=True)) * c + xj.mean((1, 2, 3), keepdim=True)
    xj = (xj - xj.mean(1, keepdim=True)) * s + xj.mean(1, keepdim=True)
    x = apply * xj + (1 - apply) * x
    g = (torch.rand(n, 1, 1, 1, device=device) < 0.2).float()
    x = g * x.mean(1, keepdim=True).expand_as(x) + (1 - g) * x
    return x.clamp(0, 1)


def aug_shapes(x):
    """Factor-preserving views for shapes: pixel noise and a small random occlusion.

    Geometric or colour augmentations would make the encoder invariant to exactly the
    factors we want to recover, so they are deliberately not used here.
    """
    n, _, h, w = x.shape
    device = x.device
    x = x + 0.06 * torch.randn_like(x)
    ph, pw = h // 4, w // 4
    oy = torch.randint(0, h - ph + 1, (n,), device=device)
    ox = torch.randint(0, w - pw + 1, (n,), device=device)
    ys = torch.arange(h, device=device)[None, :, None]
    xs = torch.arange(w, device=device)[None, None, :]
    occ = ((ys >= oy[:, None, None]) & (ys < oy[:, None, None] + ph) &
           (xs >= ox[:, None, None]) & (xs < ox[:, None, None] + pw))
    use = (torch.rand(n, device=device) < 0.5)[:, None, None]
    x = torch.where((occ & use)[:, None], torch.full_like(x, 0.5), x)
    return x.clamp(0, 1)
