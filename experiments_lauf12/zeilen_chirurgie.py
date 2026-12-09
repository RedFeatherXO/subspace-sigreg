"""Teil A Zeilen-Chirurgie am linearen fac_head (Autor ERGAENZUNG3), eval-only CPU.
Read-only ckpt-Zugriff, keine Schreibzugriffe in laufende Experimentordner.
Usage: python -u -m experiments_lauf12.zeilen_chirurgie --ckpt experiments_lauf9/results_v9_10k/delta_matched_s0/ckpt.pt --out experiments_lauf12/zeilen_teilA.json
"""
import argparse
import json
import os

import torch

from jepa_subspace.run_all import build_cfg
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
from jepa_subspace.toy import lin_r2
from experiments_lauf6.mixed_data import sample_mixed_factors, render_mixed

N = 8000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments_lauf9/results_v9_10k/delta_matched_s0/ckpt.pt")
    ap.add_argument("--out", default="experiments_lauf12/zeilen_teilA.json")
    args = ap.parse_args()
    torch.set_num_threads(4)  # CPU-Threads begrenzt wie fft-Jobs; Skalierung hat absolute Prioritaet
    device = torch.device("cpu")

    cfg = build_cfg("v3", 10)
    model = Encoder(cfg["vit"], cfg["proj_hidden"], cfg["z_dim"], cfg["fac_dim"]).to(device)
    sd = torch.load(args.ckpt, map_location="cpu")  # read-only
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()

    g = torch.Generator().manual_seed(123)
    lat, phys, shape = sample_mixed_factors(N, g)
    imgs = normalize(render_mixed(phys, shape, 32))
    latc = (lat - lat.float().mean(0)) / lat.float().std(0)
    pos_y = latc[:, 2]

    hs, zs = [], []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], 128):
            h, z = model(imgs[i:i + 128])
            hs.append(h.float()); zs.append(z.float())
    h = torch.cat(hs); z = torch.cat(zs)

    W = model.fac_head.weight  # [5, d]
    # 1) pos_y-Leserichtung v in h via OLS
    hc = h - h.mean(0)
    v = torch.linalg.lstsq(hc, pos_y.unsqueeze(1)).solution.squeeze(1)
    v = v / v.norm()
    # 2) Antwort der 5 W-Zeilen auf v
    w_resp = (W @ v).tolist()
    # Basis: pos_y lesbar aus rohem h und aus z?
    base = {"h_lin_posy": round(lin_r2(h, pos_y.unsqueeze(1)), 3),
            "z_lin_posy": round(lin_r2(z, pos_y.unsqueeze(1)), 3),
            "zfac_lin_posy": round(lin_r2(z[:, -5:], pos_y.unsqueeze(1)), 3)}
    # 3) konstruierte Zeile anhaengen (OLS pos_y ~ h)
    w_new = torch.linalg.lstsq(hc, pos_y.unsqueeze(1)).solution.squeeze(1)
    z_ext = torch.cat([z, (hc @ w_new).unsqueeze(1)], 1)
    res = {"ckpt": args.ckpt, "n": N, "base": base,
           "W_response_to_posdir": [round(x, 4) for x in w_resp],
           "posdir_norm_in_h": round(float(hc @ v @ (pos_y.std() / (hc @ v).std()).item() if False else (hc @ v).corr(pos_y.unsqueeze(1)).item() if hasattr((hc@v),'corr') else 0.0), 3)}
    # corr properly:
    hv = hc @ v
    res["posdir_corr_h_v_posy"] = round(float(torch.corrcoef(torch.stack([hv, pos_y]))[0, 1]), 3)
    res["appended_row_lin_r2_posy"] = round(lin_r2(z_ext[:, -1:], pos_y.unsqueeze(1)), 3)
    # Nullmodelle: random gauss row, shuffled W rows
    g2 = torch.Generator().manual_seed(0)
    w_rand = torch.randn(W.shape[1], generator=g2)
    res["null_random_row_lin_r2"] = round(lin_r2((hc @ w_rand).unsqueeze(1), pos_y.unsqueeze(1)), 3)
    w_shuf = W[torch.randperm(5, generator=g2)]
    res["shuffled_W_rows_lin_r2_posy"] = round(lin_r2(z[:, -5:] @ torch.zeros(5) + (hc @ w_shuf[2]).unsqueeze(1) * 0 + (hc @ w_shuf[2]).unsqueeze(1), pos_y.unsqueeze(1)), 3)
    # pos-Zeile der echten W allein:
    res["orig_posrow_lin_r2"] = round(lin_r2((hc @ W[2]).unsqueeze(1), pos_y.unsqueeze(1)), 3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
