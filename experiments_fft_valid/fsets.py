
"""Three factor sets for frequency tagging. Every renderer maps u in [0,1]^5 (per image) to images in [0,1]."""
import math, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '..')
from jepa_subspace.data import render_shapes, FACTOR_RANGES, SHAPE_FACTORS, cifar_to_float

def lerp(u, lo, hi):
    return lo + u * (hi - lo)

# ---------------------------------------------------------------- set 1: shapes-geometry
GEO_FACTORS = ["scale", "pos_x", "pos_y", "rotation", "aspect"]
GEO_RANGES = {"scale": (0.30, 0.50), "pos_x": (-0.30, 0.30), "pos_y": (-0.30, 0.30),
              "rotation": (-40.0, 40.0), "aspect_log": (math.log(0.6), math.log(1.6))}
COLOUR_PAIRS = [((0.9, 0.2, 0.2), (0.15, 0.15, 0.2)), ((0.2, 0.8, 0.3), (0.3, 0.3, 0.3)),
                ((0.2, 0.4, 0.95), (0.1, 0.1, 0.1)), ((0.95, 0.85, 0.2), (0.25, 0.2, 0.35)),
                ((0.9, 0.5, 0.1), (0.1, 0.2, 0.25)), ((0.7, 0.3, 0.9), (0.2, 0.25, 0.15)),
                ((0.9, 0.9, 0.9), (0.3, 0.15, 0.15)), ((0.2, 0.85, 0.85), (0.35, 0.3, 0.25))]

def render_geo(u, shape_cls, colour_idx, size=32, ranges=None):
    """u: tensor [n,5] in [0,1]. Anti-aliased square (0) or triangle (1)."""
    rg = GEO_RANGES if ranges is None else ranges
    n = u.shape[0]
    s = lerp(u[:, 0], *rg["scale"]); px = lerp(u[:, 1], *rg["pos_x"]); py = lerp(u[:, 2], *rg["pos_y"])
    th = lerp(u[:, 3], *rg["rotation"]) * math.pi / 180; a = torch.exp(lerp(u[:, 4], *rg["aspect_log"]))
    lin = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    X = xx[None] - px[:, None, None]; Y = yy[None] - py[:, None, None]
    c, sn = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    Xr = c * X + sn * Y; Yr = -sn * X + c * Y
    sa = torch.sqrt(a)[:, None, None]
    Xr = Xr / sa; Yr = Yr * sa  # aspect: wider for a>1
    S = s[:, None, None]
    if shape_cls == 0:
        d = torch.maximum(Xr.abs(), Yr.abs()) - 0.85 * S
    else:
        # triangle as max of three half-plane distances (normalised normals)
        d1 = Yr - 0.6 * S
        nrm = math.sqrt(1 + 1.75 ** 2)
        d2 = (-Yr - 1.1 * S + 1.75 * Xr) / nrm
        d3 = (-Yr - 1.1 * S - 1.75 * Xr) / nrm
        d = torch.maximum(d1, torch.maximum(d2, d3))
    px_w = 2.0 / size
    mask = torch.sigmoid(-d / (0.5 * px_w))
    fg, bg = COLOUR_PAIRS[colour_idx]
    fg = torch.tensor(fg).view(1, 3, 1, 1); bg = torch.tensor(bg).view(1, 3, 1, 1)
    return mask[:, None] * fg + (1 - mask[:, None]) * bg

# ---------------------------------------------------------------- set 2: photo-ops
PHOTO_FACTORS = ["brightness", "contrast", "blur", "rotation", "zoom"]
PHOTO_RANGES = {"brightness": (-0.15, 0.15), "contrast": (0.7, 1.3), "blur": (0.3, 1.5),
                "rotation": (-25.0, 25.0), "zoom": (0.7, 1.0)}

def gaussian_blur(x, sigma):
    """x [n,3,H,W], sigma [n] -> separable blur with per-image sigma (kernel radius 4, reflect pad)."""
    r = 4
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-t[None] ** 2 / (2 * sigma[:, None] ** 2)); k = k / k.sum(1, keepdim=True)  # [n, 9]
    n, C, H, Wd = x.shape
    xp = F.pad(x, (r, r, r, r), mode="reflect")
    # horizontal
    cols = torch.stack([xp[..., :, i:i + Wd] for i in range(2 * r + 1)], -1)  # [n,C,H+2r,W,9]
    xh = (cols * k[:, None, None, None, :]).sum(-1)
    rows = torch.stack([xh[..., i:i + H, :] for i in range(2 * r + 1)], -1)  # [n,C,H,W,9]
    return (rows * k[:, None, None, None, :]).sum(-1)

def render_photo(u, base, ranges=None):
    """u [n,5] in [0,1]; base [3,32,32] float in [0,1]. Order: rotate+zoom, blur, contrast, brightness.
    No clamping (clamping would make the ops non-smooth)."""
    rg = PHOTO_RANGES if ranges is None else ranges
    n = u.shape[0]
    b = lerp(u[:, 0], *rg["brightness"]); c = lerp(u[:, 1], *rg["contrast"]); sg = lerp(u[:, 2], *rg["blur"])
    th = lerp(u[:, 3], *rg["rotation"]) * math.pi / 180; z = lerp(u[:, 4], *rg["zoom"])
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = z * torch.cos(th); theta[:, 0, 1] = -z * torch.sin(th)
    theta[:, 1, 0] = z * torch.sin(th); theta[:, 1, 1] = z * torch.cos(th)
    x = base[None].expand(n, -1, -1, -1)
    grid = F.affine_grid(theta, (n, 3, 32, 32), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = gaussian_blur(x, sg)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c[:, None, None, None] + m
    return x + b[:, None, None, None]

# ---------------------------------------------------------------- set 3: shapes-original
ORIG_FACTORS = list(SHAPE_FACTORS)

def render_orig(u, shape_cls, ranges=None):
    rg = FACTOR_RANGES if ranges is None else ranges
    lo = torch.tensor([rg[k][0] for k in ORIG_FACTORS]); hi = torch.tensor([rg[k][1] for k in ORIG_FACTORS])
    fac = lo + u * (hi - lo)
    return render_shapes(fac, torch.full((u.shape[0],), shape_cls, dtype=torch.long), 32)
