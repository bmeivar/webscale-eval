"""Fig. 2: the per-query law vs the homogeneous model (left) and the per-query hardness
histogram at 100M (right), DINOv3 on ILIAS.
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
    ax[1].hist(np.log10(xq[xq > 0]), bins=35, color="#5b8db8")
    ax[1].set_xlabel(r"$\log_{10} x_q$ (per-query hardness)")
    ax[1].set_ylabel("# queries")
    ax[1].set_title(f"Hardness $\\approx$ log-uniform (immune={(xq == 0).mean():.2f})")
    ax[1].grid(alpha=.25)
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "law.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "law.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'law.png'}")
