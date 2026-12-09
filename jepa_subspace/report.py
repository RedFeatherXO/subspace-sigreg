"""Aggregate results.json files into a summary table and a plot."""
import glob
import json
import os

KEY_METRICS = [
    ("shapes_sub_mcc", "MCC subspace (1 axis = 1 factor)"),
    ("shapes_sub_dep_others", "Axis from other axes (folding)"),
    ("h_mlp_r2_pos_x", "pos_x in backbone h (MLP)"),
    ("cifar_probe_h", "CIFAR probe acc (backbone)"),
    ("shapes_full_r2_mean", "Shapes R2 (full z)"),
    ("shapes_full_dci_d", "DCI disentanglement (full z)"),
    ("shapes_full_dci_c", "DCI completeness (full z)"),
    ("shapes_full_mig", "MIG (full z)"),
    ("shapes_sub_r2_mean", "Shapes R2 (6-dim subspace)"),
    ("shapes_sub_mig", "MIG (6-dim subspace)"),
    ("shapes_full_mlp_r2_pos_x", "MLP R2 pos_x (full z)"),
    ("shapes_sub_mlp_r2_mean", "MLP R2 (6-dim subspace)"),
]


def write_report(out_dir):
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(out_dir, "*", "results.json"))]
    if not rows:
        return
    conds = sorted({r["condition"] for r in rows})
    metrics = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))
                      and k not in ("seed", "steps")})

    def stats(cond, m):
        vals = [r[m] for r in rows if r["condition"] == cond and m in r]
        if not vals:
            return float("nan"), float("nan"), 0
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return mean, sd, len(vals)

    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        f.write("metric," + ",".join(f"{c}_mean,{c}_std,{c}_n" for c in conds) + "\n")
        for m in metrics:
            f.write(m + "," + ",".join("{:.4f},{:.4f},{}".format(*stats(c, m)) for c in conds) + "\n")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("| metric | " + " | ".join(conds) + " |\n|---|" + "---|" * len(conds) + "\n")
        for m, label in KEY_METRICS:
            cells = []
            for c in conds:
                mean, sd, n = stats(c, m)
                cells.append(f"{mean:.3f} ± {sd:.3f} (n={n})")
            f.write(f"| {label} | " + " | ".join(cells) + " |\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        km = [(m, l) for m, l in KEY_METRICS if any(m in r for r in rows)]
        fig, axes = plt.subplots(1, len(km), figsize=(3.2 * len(km), 3.4))
        for ax, (m, label) in zip(axes, km):
            means = [stats(c, m)[0] for c in conds]
            sds = [stats(c, m)[1] for c in conds]
            ax.bar(range(len(conds)), means, yerr=sds, capsize=4, color=["#888780", "#D85A30", "#7F77DD", "#1D9E75", "#BA7517"][:len(conds)])
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
            ax.set_title(label, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "summary.png"), dpi=130)
        plt.close(fig)
    except ImportError:
        pass
