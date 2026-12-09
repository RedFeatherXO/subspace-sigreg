"""A2 Sonden-Konsistenz (KORREKTUR_AUTOR_A2_SONDEN.md): EINHEITLICHES Protokoll, v9 3 Seeds, CPU, eval-only.
OLS roh h / OLS PCA-5 (PCA nur auf Train-Split gefittet) / MLP mit Early Stopping / Nullmodelle.
Erwartung NEUTRAL (preregistriert): Entscheidend = Konvergenz oder Divergenz der Leser.
Usage: python -u -m experiments_lauf14.a2_sonden --out experiments_lauf14/a2_results.json
"""
import argparse
import glob
import json
import os

import torch
import torch.nn as nn

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from jepa_subspace.toy import lin_r2
from experiments_lauf6.mixed_data import sample_mixed_factors, render_mixed

N = 8000


def mlp_es(htr, ytr, hte, yte, hidden=256, epochs=300, lr=1e-3, patience=30):
    """MLP with early stopping on validation (fixed split)."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(htr.shape[1], hidden), nn.GELU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, best_ep, bad = -1e9, 0, 0
    for ep in range(epochs):
        opt.zero_grad()
        pred = m(htr).squeeze(1)
        loss = ((pred - ytr) ** 2).mean()
        loss.backward(); opt.step()
        with torch.no_grad():
            pv = m(hte).squeeze(1)
            r2 = 1 - ((pv - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
        if r2 > best:
            best, bad = r2.item(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return round(best, 3)


def run_ckpt(ckpt, device):
    cfg = build_cfg("v3", 10)
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    g = torch.Generator().manual_seed(123)
    lat, phys, shape = sample_mixed_factors(N, g)
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    imgs = normalize(render_mixed(phys, shape, 32))
    hs = []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], 128):
            h, _ = model(imgs[i:i + 128].to(device))
            hs.append(h.float().cpu())
    h = torch.cat(hs)
    y = latc[:, 2]  # pos_y
    n_tr = int(0.75 * N)
    htr, hte = h[:n_tr], h[n_tr:]
    ytr, yte = y[:n_tr], y[n_tr:]
    # (a) OLS roh
    ols_raw = round(lin_r2(h, y.unsqueeze(1)), 3)
    # (b) OLS auf PCA-5, PCA nur auf Train-Split gefittet
    hc = htr - htr.mean(0)
    _, _, v = torch.pca_lowrank(hc, q=5)
    pca_all = h @ v
    ols_pca = round(lin_r2(pca_all, y.unsqueeze(1)), 3)
    # (c) MLP mit Early Stopping, gleicher Split
    mlp = mlp_es(htr, ytr, hte, yte)
    # (d) Nullmodelle: Input-Shuffle + untrainiert
    g2 = torch.Generator().manual_seed(0)
    y_shuf = y[torch.randperm(N, generator=g2)]
    null_shuffle = round(lin_r2(h, y_shuf.unsqueeze(1)), 3)
    torch.manual_seed(123)
    mu = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"])
    with torch.no_grad():
        hu = []
        for i in range(0, imgs.shape[0], 128):
            hh, _ = mu(imgs[i:i + 128])
            hu.append(hh.float())
    null_untrained = round(lin_r2(torch.cat(hu), y.unsqueeze(1)), 3)
    return {"ols_raw": ols_raw, "ols_pca5_trainfit": ols_pca, "mlp_es": mlp,
            "null_shuffle": null_shuffle, "null_untrained": null_untrained}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf14/a2_results.json")
    args = ap.parse_args()
    torch.set_num_threads(4)  # CPU-parallel zur GPU-Queue
    device = torch.device("cpu")
    res = {}
    for ck in sorted(glob.glob("experiments_lauf9/results_v9_10k/delta_matched_s*/ckpt.pt")):
        seed = ck.split("_s")[-1].split("/")[0]
        print("v9 s", seed, flush=True)
        res[f"s{seed}"] = run_ckpt(ck, device)
        print(" ", res[f"s{seed}"], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
