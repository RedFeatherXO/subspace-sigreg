"""Generate Schubladen_<Lauf>.html 1:1 from the existing template (Schubladen_Lauf3_Pilot.html).

Usage: python make_schubladen.py <results_dir> <out.html> <title> <sub>
Reads results_dir/*/results.json, averages shapes_sub_corr_matrix + shapes_sub_kurtosis over seeds
per condition, reuses hist/sub/ev from the first run if present (else empty -> gauges render empty).
"""
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(ROOT, "Schubladen_Lauf3_Pilot.html")


def main(results_dir, out_html, title, sub):
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(results_dir, "*", "results.json"))]
    if not rows:
        print("no results in", results_dir)
        return
    conds = sorted({r["condition"] for r in rows})
    factors = ["scale", "pos_x", "pos_y", "hue", "bg"]
    fac_dim = 5

    def m(rs, k):
        v = [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]
        return statistics.mean(v) if v else None

    def mmat(rs, k):
        ms = [r.get(k) for r in rs if isinstance(r.get(k), list) and r.get(k)]
        if not ms:
            return None
        n = len(ms[0])
        return [[statistics.mean([x[i][j] for x in ms if len(x) > i and len(x[i]) > j]) for j in range(len(ms[0][i]))] for i in range(n)]

    cond_obj = {}
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        corr = mmat(rs, "shapes_sub_corr_matrix")
        if corr is None:
            corr = [[0.0] * len(factors) for _ in range(fac_dim)]
        kurt_list = [r.get("shapes_sub_kurtosis") for r in rs if isinstance(r.get("shapes_sub_kurtosis"), list)]
        kurt = statistics.mean([k for kl in kurt_list for k in kl]) if kurt_list else 0.0
        first = rs[0]
        cond_obj[c] = {
            "hist": first.get("shapes_sub_hist") or [[0] * 32 for _ in range(fac_dim)],
            "corr": corr,
            "sub": first.get("shapes_sub_scatter", []),
            "pca": first.get("shapes_sub_pca", []),
            "h": first.get("shapes_backbone_pca", []),
            "ev": first.get("shapes_sub_ev") or [0.1] * fac_dim,
            "kurt": kurt,
            "mcc": m(rs, "shapes_sub_mcc"),
            "dep": m(rs, "shapes_sub_dep_others"),
            "h_posy": m(rs, "h_mlp_r2_pos_y"),
        }

    # template expects conds = [[name, label, rule], ...], cond = {name: {...}}
    data = {
        "title": title, "sub": sub, "factors": factors, "fac_dim": fac_dim,
        "z_dim": 64, "f": [], "shape": [],
        "conds": [[c, c, "uniform"] for c in conds],
        "cond": cond_obj,
    }
    tpl = open(TEMPLATE, encoding="utf-8").read()
    pat = re.compile(r'window\.__DATA__=\{.*?\};</script>', re.S)
    new = pat.sub("window.__DATA__=" + json.dumps(data) + ";</script>", tpl, count=1)
    open(out_html, "w", encoding="utf-8").write(new)
    print("written", out_html, "conds:", conds)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
