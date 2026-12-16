"""Plot FastClustGDD distillation speedup and ACC delta summary figure."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASETS = ("cora", "citeseer", "flickr", "ogbn-arxiv", "reddit")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(Path(__file__).resolve().parent / "results.json"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "fig_summary.png"))
    args = parser.parse_args()

    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    agg = data["aggregate"]
    paired = data["paired"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    x = np.arange(len(DATASETS))

    # Left panel: Distillation time comparison
    w = 0.26
    t_caar = [agg[ds]["caar_b"]["distill_s"][0] for ds in DATASETS]
    t_s1 = [agg[ds]["stage1_paftr"]["distill_s"][0] for ds in DATASETS]
    t_s2 = [agg[ds]["stage2_ridge_paftr"]["distill_s"][0] for ds in DATASETS]

    b0 = ax1.bar(x - w, t_caar, width=w, label="CAAR-B Baseline", color="#64748b")
    b1 = ax1.bar(x, t_s1, width=w, label="Stage 1: PA-FTR", color="#3b82f6")
    b2 = ax1.bar(x + w, t_s2, width=w, label="Stage 2: Ridge+Sinkhorn+PA-FTR", color="#10b981")

    for i, ds in enumerate(DATASETS):
        speedup = t_caar[i] / max(t_s2[i], 1e-6)
        ax1.text(
            x[i] + w, t_s2[i] + max(t_caar) * 0.015,
            f"{t_s2[i]:.2f}s\n({speedup:.1f}x)",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065f46",
        )
        ax1.text(
            x[i] - w, t_caar[i] + max(t_caar) * 0.015,
            f"{t_caar[i]:.1f}s",
            ha="center", va="bottom", fontsize=7.5, color="#334155",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(DATASETS, fontsize=9.5)
    ax1.set_ylabel("Distillation Time (s)", fontsize=10)
    ax1.set_title("Distillation Time: Baseline vs FastClustGDD", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(t_caar) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right panel: Paired ACC delta vs CAAR-B (pp) with 95% t-CI error bars
    comps = [
        ("stage1_paftr vs caar_b", "Stage 1: PA-FTR (600ep)", "#3b82f6"),
        ("stage2_ridge_paftr vs caar_b", "Stage 2: FastClustGDD (600ep)", "#10b981"),
        ("stage3_gcn300_hard vs caar_b", "Stage 3: FastClustGDD (300ep hard)", "#f59e0b"),
    ]
    for idx, (comp_key, label, color) in enumerate(comps):
        means, err_lo, err_hi = [], [], []
        for ds in DATASETS:
            m, lo, hi = paired[ds][comp_key]["acc_pp"]
            means.append(m)
            err_lo.append(m - lo)
            err_hi.append(hi - m)
        offset = (idx - 1) * w
        ax2.bar(x + offset, means, width=w, label=label, color=color, alpha=0.9)
        ax2.errorbar(
            x + offset, means, yerr=[err_lo, err_hi],
            fmt="none", ecolor="#1e293b", elinewidth=1.0, capsize=2.5,
        )

    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.axhline(-1.0, color="#ef4444", linestyle="--", linewidth=1.1, label="Tolerance (-1.0 pp)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(DATASETS, fontsize=9.5)
    ax2.set_ylabel("Paired ACC Delta vs CAAR-B (pp)", fontsize=10)
    ax2.set_title("Downstream Test ACC Delta (mean & 95% t-CI)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-10.5, 4.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.0, loc="lower left")

    plt.tight_layout()
    out_path = Path(args.output)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
