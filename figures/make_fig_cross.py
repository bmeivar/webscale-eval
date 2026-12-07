"""Fig. 3: INSTRE against the ILIAS 100M pool (left) and the clustering sensitivity of the law on
ILIAS (right): clusters of size c are modelled as N/c effective distractors.
Needs RESULTS/map_law/instre_dinov3.npz and RESULTS/map_law/ilias_dinov3.npz.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, FIGS

if __name__ == "__main__":
    plt.rcParams.update({"font.size": 14, "axes.linewidth": 1.1})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    d = np.load(RESULTS / "map_law" / "instre_dinov3.npz")
    g = np.clip(np.array(d["grid"], float), 1, None)
    ax[0].plot(g, d["law"], "ko-", lw=2, ms=6, label="measured mAP")
    ax[0].plot(g, d["glob"], "^:", color="#c0392b", lw=2, label="homogeneous")
    ax[0].plot(int(d["M"]), float(d["true_map"]), "*", color="#f1c40f", ms=18, mec="black", mew=0.7,
               label=f"true @100M = {float(d['true_map']):.2f}")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("number of distractors $N$")
    ax[0].set_ylabel("mAP@1000")
    ax[0].set_title("INSTRE + ILIAS-100M")
    ax[0].legend(fontsize=11)
    ax[0].grid(alpha=.25, which="both")

    d2 = np.load(RESULTS / "map_law" / "ilias_dinov3.npz")
    grid = np.array(d2["grid"], float)
    g2 = np.clip(grid, 1, None)
    law = np.array(d2["law"], float)
    lg = np.log10(g2)
    ax[1].plot(g2, law, "ko-", lw=2, ms=6, label="measured (real order)")
    for c, st in zip([2, 5, 10], ["--", "-.", ":"]):
        ax[1].plot(g2, np.interp(np.log10(np.clip(grid / c, 1, None)), lg, law), st, color="#1f77b4", lw=2,
                   label=f"law, cluster $c={c}$")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("number of distractors $N$")
    ax[1].set_ylabel("mAP@1000")
    ax[1].set_title("Independence: clustering is conservative")
    ax[1].legend(fontsize=10)
    ax[1].grid(alpha=.25, which="both")
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig_cross.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_cross.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'fig_cross.png'}")
