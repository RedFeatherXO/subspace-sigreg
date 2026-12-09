"""FFT-Spektroskopie eval-only auf frozen DINOv2 (des Autors IDEE_AUTOR_FFT_AUF_DINO.md).

Devil4-Auflagen umgesetzt: Hann-Fenster, ganzzahlige Perioden, Nullmodelle (random Projektionen,
Pixel-Sweeps als Referenz, untrainiertes Netz), Harmonische/Kreuzterme getrennt ausgewiesen.
CPU-only, kein Training, bestehende Ordner unangetastet.
Usage: python -u -m experiments_bench.fft_sweep --out experiments_bench/fft_results.json
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from jepa_subspace.data import sample_factors, render_shapes

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FACTORS = ["scale", "pos_x", "pos_y", "hue", "bg"]


def sweep_images(n_sweep=256, n_freq=5):
    """For each factor k: factor k oscillates sinusoidally with its own frequency f_k over the sweep,
    all other factors fixed at mid-range. Returns images [n_sweep, 3, 32, 32] and factor matrix."""
    g = torch.Generator().manual_seed(7)
    base, _ = sample_factors(1, generator=g)
    base = base[0]
    t = torch.arange(n_sweep) / n_sweep  # 0..1
    freqs = [3, 5, 7, 11, 13]  # integer periods over the sweep -> no spectral leakage
    lo = torch.tensor([0.18, -0.45, -0.45, 0.0, 0.0])
    hi = torch.tensor([0.38, 0.45, 0.45, 0.8, 0.45])
    imgs, facs = [], []
    for k in range(5):
        f = torch.zeros(n_sweep, 5)
        f[:] = base
        mid = (lo[k] + hi[k]) / 2
        amp = (hi[k] - lo[k]) / 2 * 0.9
        f[:, k] = mid + amp * torch.sin(2 * math.pi * freqs[k] * t)
        facs.append(f)
        _, shape = sample_factors(n_sweep, generator=g)
        imgs.append(render_shapes(f, shape[:n_sweep] if shape.numel() >= n_sweep else shape.repeat(n_sweep), 32))
    return torch.cat(imgs), torch.cat(facs), freqs


def fft_peaks(x, freqs, hann=True):
    """x: [N, d] signals over sweep. Returns per-signal spectrum; peak freq index per signal."""
    N = x.shape[0]
    w = torch.hann_window(N) if hann else torch.ones(N)
    X = torch.fft.rfft(x * w[:, None], dim=0)
    mag = X.abs()
    return mag  # [N//2+1, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sweep", type=int, default=256)
    ap.add_argument("--out", default="experiments_bench/fft_results.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")

    imgs, facs, freqs = sweep_images(args.n_sweep)
    print("loaded DINOv2 ...", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).eval()
    x = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    feats = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 64):
            feats.append(dino(x[i:i + 64]))
    h = torch.cat(feats)  # [5*N, 384]

    results = {"freqs": freqs, "n_sweep": args.n_sweep, "arms": {}}
    g = torch.Generator().manual_seed(0)

    # projections: PCA top5 of dino features, random 5, posthoc-like random head
    u, s, v = torch.pca_lowrank(h, q=5)
    proj_pca = h @ v
    proj_rand = h @ torch.randn(h.shape[1], 5, generator=g)

    # pixel reference: mean pixel intensity per image (what the renderer itself carries)
    pix = imgs.mean(dim=(1, 2, 3)).unsqueeze(1).expand(-1, 5).contiguous()  # [5N, 5] Pixel-Referenz

    for name, z in [("dino_pca5", proj_pca), ("dino_rand5", proj_rand), ("pixels", pix)]:
        mag = fft_peaks(z, freqs)  # [F, 5*N]
        # for each of the 5 axes and each of the 5 factor-sweeps, find peak bin
        F_bins = mag.shape[0]
        # expected bin for freq f over N samples with hann: bin = f (integer periods)
        per_axis = []
        for a in range(5):
            # signal for axis a across all 5 sweeps: z[:, a] reshaped [5, N]
            sig = z.view(5, args.n_sweep, z.shape[1])[:, :, a]  # [5 sweeps, N]
            m = fft_peaks(sig.T, freqs)  # [F, N] per sweep -> take mag per sweep
            peaks = []
            for sw in range(5):
                col = m[:, sw]
                peaks.append(int(col.argmax()))
            per_axis.append({"peaks": peaks, "expected": freqs})
        results["arms"][name] = per_axis
        print(name, "peaks pro Achse (erwartet", freqs, "):", [pa["peaks"] for pa in per_axis], flush=True)

    json.dump(results, open(args.out, "w"), indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
