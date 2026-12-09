"""PREREG-Auswerter lauf9: prueft pro Seed die in PREREG.md festgelegten Kriterien.
Usage: python -u -m experiments_lauf9.eval_prereg [--out experiments_lauf9/results_v9_10k]
Schreibt experiments_lauf9/ERGEBNIS_LAUF9.md (ueberschreibt Skelett, sobald results.json da).
"""
import argparse
import glob
import json
import os
import statistics

OUT_MD = "experiments_lauf9/ERGEBNIS_LAUF9.md"


def load(out):
    rows = []
    for d in sorted(glob.glob(os.path.join(out, "delta_matched_s*/"))):
        p = os.path.join(d, "results.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf9/results_v9_10k")
    args = ap.parse_args()
    rows = load(args.out)
    lines = ["# ERGEBNIS_LAUF9 (ideenmotor [NEXT] lauf9_mixed_matched_10k_pilot)",
             "",
             "Design: mixed_vit delta_matched, 10000 steps, seeds 0 1 2, AMP, lam=0.05 (BASE), reg ab step 0. PREREG.md vor Start.",
             "Vergleichsanker: Lauf 6 night matched @5600 mcc 0.336; Lauf 5 @10k uniform h_posy 0.996; Lauf 8 Sweep @2k negativ.",
             "",
             "| seed | steps | sub_mcc | h_pos_x | h_pos_y | dep? | kurt_axes | train_min |",
             "|---|---|---|---|---|---|---|---|"]
    hps, mccs, kurts = [], [], []
    for r in rows:
        hps.append(r["h_mlp_r2_pos_y"]); mccs.append(r["sub_mcc"])
        kurts.append(r.get("kurt_axes", []))
        lines.append(f"| {r['seed']} | {r['steps']} | {r['sub_mcc']:.3f} | {r.get('h_mlp_r2_pos_x', 0):+.3f} | {r['h_mlp_r2_pos_y']:+.3f} | - | {[round(k,2) for k in r.get('kurt_axes', [])]} | {r.get('train_minutes', 0):.1f} |")
    lines += [""]
    if len(rows) >= 2:
        lines.append(f"Mittel ueber {len(rows)} Seeds: h_posy {statistics.mean(hps):+.3f} ± {statistics.stdev(hps) if len(hps)>1 else 0:.3f}, mcc {statistics.mean(mccs):.3f}.")
        pos = statistics.mean(hps) > 0.3 and (len(hps) < 2 or statistics.stdev(hps) < 0.2)
        lines += ["",
                  f"**PREREG-Entscheid: {'POSITIV' if pos else 'NEGATIV/offen'}** — h_posy {'seed-stabil positiv' if pos else 'nicht seed-stabil positiv'} (Kriterium > +0.3).",
                  "Positiv -> Skalierung 20:00 vorbereiten; Negativ -> Stufe 2 Posthoc auf eigenem delta-Backbone (laut PREREG).",
                  ""]
    else:
        lines += [f"Bisher {len(rows)}/3 Seeds — Skelett, finale Entscheidung nach letztem Eval.", ""]
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    print(f"ERGEBNIS_LAUF9.md: {len(rows)}/3 seeds, h_posy mean {statistics.mean(hps) if hps else float('nan'):+.3f}")


if __name__ == "__main__":
    main()
