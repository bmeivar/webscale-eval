"""Fig. 2: the per-query law vs the homogeneous model (left) and the per-query hardness
histogram at 100M with its power-law fit (right), DINOv3 on ILIAS.
Needs RESULTS/map_law/ilias_dinov3.npz and RESULTS/hardness/ilias_dinov3_vitl16.npz.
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
    d = np.load(RESULTS / "map_law" / "ilias_dinov3.npz")
    g = np.clip(np.array(d["grid"], float), 1, None)
    M, true = int(d["M"]), float(d["true_map"])
    xq = np.load(RESULTS / "hardness" / "ilias_dinov3_vitl16.npz")["xq"]
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(g, d["law"], "ko-", lw=2, ms=5, label="measured mAP")
    ax[0].plot(g, d["glob"], "^:", color="#c0392b", lw=2, label="homogeneous (single $x$)")
    ax[0].plot(M, true, "*", color="#f1c40f", ms=20, mec="black", mew=0.7, label=f"true @100M = {true:.2f}")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("number of distractors $N$")
    ax[0].set_ylabel("mAP@1000")
    ax[0].set_title("Law vs. measured (DINOv3-L, ILIAS)")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=.25, which="both")
    xqp = xq[xq > 0]
    immune = (xq == 0).mean()
    counts, edges, _ = ax[1].hist(np.log10(xqp), bins=35, color="#5b8db8", label="per-query hardness")
    xmin = 1e-7
    xf = xqp[xqp >= xmin]
    alpha = 1 + len(xf) / np.sum(np.log(xf / xmin))
    lo, hi = 10 ** edges[:-1], 10 ** edges[1:]
    expected = np.where(lo >= xmin, len(xf) * ((lo / xmin) ** (1 - alpha) - (hi / xmin) ** (1 - alpha)), np.nan)
    ax[1].plot((edges[:-1] + edges[1:]) / 2, expected, "--", color="#c0392b", lw=2.2,
               label=rf"power law $x^{{-\alpha}}$, $\alpha\approx{alpha:.1f}$")
    ax[1].set_xlabel(r"$\log_{10} x_q$ (per-query hardness)")
    ax[1].set_ylabel("# queries")
    ax[1].set_title(f"Per-query hardness: {1 - immune:.0%} resolved (immune = {immune:.2f})")
    ax[1].legend(fontsize=10)
    print(f"power-law exponent alpha={alpha:.3f} (MLE, x >= {xmin:g}), immune={immune:.3f}")
    ax[1].grid(alpha=.25)
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "law.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "law.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'law.png'}")
