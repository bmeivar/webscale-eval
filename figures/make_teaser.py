"""Fig. 1: true mAP@1000 vs gallery size for the five ILIAS backbones (from the released per-query
hardness), the true 100M value (star) and the tail-aware estimate from 5% (circle).
Needs RESULTS/ilias_full/<backbone>.npz and RESULTS/sample_size_draws/<backbone>.npz.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, FIGS, K_ILIAS, SAMPLE_ROWS
from webscale_eval.estimator import map_curve

LABEL = {"dinov2_vitl14": "DINOv2-L", "dinov3_vitl16": "DINOv3-L", "pe_core_336": "PE-core-L",
        "siglip_384": "SigLIP-L", "siglip2_512": "SigLIP2-L"}
COL = {"dinov2_vitl14": "#1f77b4", "dinov3_vitl16": "#2ca02c", "pe_core_336": "#9467bd",
       "siglip_384": "#d62728", "siglip2_512": "#e377c2"}
PLOT_ORDER = ["dinov3_vitl16", "pe_core_336", "siglip2_512", "siglip_384", "dinov2_vitl14"]

if __name__ == "__main__":
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.axvspan(-2e6, SAMPLE_ROWS, color="#dfeaf7", alpha=.55, lw=0)
    ax.axvline(SAMPLE_ROWS, color="#2471a3", ls="--", lw=1.3)
    for bb in PLOT_ORDER:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        M, true = int(d["M"]), float(d["true_map"])
        grid = np.unique(np.round(np.logspace(0, np.log10(M), 44)).astype(int))
        curve = map_curve(list(d["pos_sims"]), list(d["xq_full"]), grid, K_ILIAS)
        s = np.load(RESULTS / "sample_size_draws" / f"{bb}.npz")
        pred = float(s["mean_pred"][int(np.argmin(np.abs(np.array(s["grid"]) - SAMPLE_ROWS)))])
        c = COL[bb]
        ax.plot(grid, curve, "-", color=c, lw=2.3, label=LABEL[bb], zorder=3)
        ax.plot(M, true, "*", color=c, ms=17, mec="black", mew=.7, zorder=5)
        ax.plot(M, pred, "o", color="white", mec=c, mew=2.0, ms=9, zorder=6)
    ax.set_xlim(-2e6, 1.03e8)
    ax.set_ylim(0.10, 1.0)
    ax.set_xlabel("number of distractors $N$")
    ax.set_ylabel("mAP@1000")
    ax.annotate("5% sample\n(5M, our budget)", xy=(SAMPLE_ROWS, 0.55), xytext=(1.4e7, 0.72), fontsize=11,
                color="#2471a3", ha="left", arrowprops=dict(arrowstyle="->", color="#2471a3", lw=1.4))
    ax.plot([], [], "*", color="gray", ms=15, mec="black", mew=.6, label="true @100M")
    ax.plot([], [], "o", color="white", mec="gray", mew=2.0, ms=9, label="EVT estimate (from 5%)")
    ax.set_title("From a 5% sample the tail-aware estimate recovers each 100M value ($\\circ$ on $\\star$);\n"
                 "naive subset evaluation there (curves at the line) overstates it by $+0.08$ to $+0.13$", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=10.5, framealpha=.95)
    ax.grid(alpha=.25)
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"teaser.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {FIGS / 'teaser.png'}")
