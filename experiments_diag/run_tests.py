"""Run all diagnostic tests for matched vs all_uniform. CPU-only, sequential, resumable.

Design (after devil's-advocate review):
  Phase 1: oracle first (matched_oracle, 5 seeds) — can the world be solved at all?
  Phase 2: lam sweep at noise=0.02 for matched / all_uniform / all_gauss / no_reg (3 seeds)
  Phase 3: 2D lam x noise heatmap for matched vs all_uniform difference (3 seeds)
  Phase 4: EP vs quantile rule for matched (Claude's tail-sensitive test idea), 2 lam values
  Phase 5: render world (all_uniform vs matched with correct mixed KINDS, 3 seeds, 1500 steps)
Results -> experiments_diag/diag_results.json (appended per run, resumable)
"""
import json
import os
import time

import torch

from experiments_diag.toy2_ext import run_one
from experiments_diag.render_world import run_render

OUT = os.path.join(os.path.dirname(__file__), "diag_results.json")
STEPS = 2500


def load_done():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return []


def save(rows):
    json.dump(rows, open(OUT, "w"), indent=2)


def key(r):
    return (r.get("phase"), r["cond"], r["seed"], r.get("lam"), r.get("noise"),
            r.get("strength"), r.get("d_x"), r.get("steps"))


def already(rows, phase, cond, seed, **kw):
    for r in rows:
        if r.get("phase") == phase and r["cond"] == cond and r["seed"] == seed:
            if all(r.get(k) == v for k, v in kw.items()):
                return True
    return False


def main():
    torch.set_num_threads(4)
    rows = load_done()
    t0 = time.time()

    def do(phase, cond, seed, **kw):
        if already(rows, phase, cond, seed, **kw):
            return
        t = time.time()
        if phase == "render":
            r = run_render(cond, seed, steps=kw.pop("steps", 1500), lam=kw.get("lam", 0.05),
                          jitter=kw.get("jitter", 0.05), noise=kw.get("noise", 0.02))
        else:
            r = run_one(cond, seed, steps=kw.pop("steps", STEPS), lam=kw.get("lam", 0.05),
                        noise=kw.get("noise", 0.02), strength=kw.get("strength", 1.5),
                        d_x=kw.get("d_x", 20))
        r["phase"] = phase
        r["seconds"] = round(time.time() - t, 1)
        rows.append(r)
        save(rows)
        mcc_v = f"{r['mcc']:.3f}" if r.get("mcc") == r.get("mcc") else "nan"
        print(f"[{phase}] {cond} s{seed} lam={r.get('lam')} noise={r.get('noise')} "
              f"MCC={mcc_v} addr={r.get('address_hits')} ({r['seconds']:.0f}s)", flush=True)

    # Phase 1: oracle
    for seed in range(5):
        do("p1_oracle", "matched_oracle", seed, lam=0.05, noise=0.02)

    # Phase 2: lam sweep, noise=0.02
    for cond in ("matched", "all_uniform", "all_gauss", "no_reg"):
        for lam in (0.0, 0.05, 0.2, 0.5, 1.0):
            if cond == "no_reg" and lam != 0.0:
                continue
            for seed in range(3):
                do("p2_lamsweep", cond, seed, lam=lam, noise=0.02)

    # Phase 3: 2D lam x noise (matched vs all_uniform), plus controls at corners
    for cond in ("matched", "all_uniform"):
        for lam in (0.05, 0.5):
            for noise in (0.02, 0.3):
                for seed in range(3):
                    do("p3_2d", cond, seed, lam=lam, noise=noise)
    for cond in ("all_gauss", "no_reg"):
        for lam in (0.05, 0.5):
            for noise in (0.02, 0.3):
                for seed in range(3):
                    if cond == "no_reg":
                        lam = 0.0
                    do("p3_2d", cond, seed, lam=lam, noise=noise)

    # Phase 4: EP vs quantile rule for matched
    for cond in ("matched", "matched_quantile"):
        for lam in (0.05, 0.5):
            for seed in range(3):
                do("p4_rule", cond, seed, lam=lam, noise=0.02)

    # Phase 5: render world
    for cond in ("all_uniform", "matched"):
        for seed in range(3):
            do("render", cond, seed, steps=1500, lam=0.05, noise=0.02)

    print(f"\nAll done in {time.time() - t0:.0f}s. {len(rows)} runs -> {OUT}")


if __name__ == "__main__":
    main()
