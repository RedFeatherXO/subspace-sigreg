"""PREREG-Auswerter lauf11: delta_matched_posfree vs delta_matched (Kontrolle), Kriterium full_posy/h_posy.
Usage: python -u -m experiments_lauf11.eval_prereg [--out experiments_lauf11/results_v11_pilot]
"""
import argparse
import glob
import json
import os
import statistics

OUT_MD = "experiments_lauf11/ERGEBNIS_LAUF11.md"


def load(out):
    rows = []
    for d in sorted(glob.glob(os.path.join(out, "*_s*/"))):
        p = os.path.join(d, "results.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments_lauf11/results_v11_pilot")
    args = ap.parse_args()
    rows = load(args.out)
    lines = ["# ERGEBNIS_LAUF11 (lauf11_pos_preserve_pilot)",
             "",
             "Design: delta_matched (Kontrolle) vs delta_matched_posfree (pos-Achsen aus der Regel), 2 Seeds, 4000 steps, mixed, lam=0.05. PREREG.md vor Start.",
             "",
             "| cond | seed | sub_mcc | h_posy | full_posy | addr |",
             "|---|---|---|---|---|---|"]
    by = {}
    for r in rows:
        lines.append(f"| {r['condition']} | {r['seed']} | {r['sub_mcc']:.3f} | {r['h_mlp_r2_pos_y']:+.3f} | {r['full_posy']:+.3f} | {r['address_hits']:.2f} |")
        by.setdefault(r["condition"], []).append(r)
    lines += [""]
    if all(len(v) >= 2 for v in by.values()) and len(by) == 2:
        pf = [r["full_posy"] for r in by["delta_matched_posfree"]]
        mf = [r["full_posy"] for r in by["delta_matched"]]
        hp = [r["h_mlp_r2_pos_y"] for r in by["delta_matched_posfree"]]
        mcc_pf = statistics.mean(r["sub_mcc"] for r in by["delta_matched_posfree"])
        pos = statistics.mean(pf) > statistics.mean(mf) + 0.1 and statistics.mean(hp) > 0.3 and mcc_pf >= 0.25
        lines += [f"posfree full_posy {statistics.mean(pf):+.3f} vs matched {statistics.mean(mf):+.3f}; posfree h_posy {statistics.mean(hp):+.3f}, mcc {mcc_pf:.3f}.",
                  f"**PREREG-Entscheid: {'POSITIV' if pos else 'NEGATIV'}** — posfree besser UND h_posy>0.3 UND mcc>=0.25.",
                  "Positiv -> pos aus der Regel nehmen (Stufe-2-Ergebnis); Negativ -> [PAUSE] bis nach Skalierung 20:00.", ""]
    else:
        lines += [f"Bisher {len(rows)}/4 runs — Skelett.", ""]
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    print(f"ERGEBNIS_LAUF11.md: {len(rows)}/4 runs")


if __name__ == "__main__":
    main()
