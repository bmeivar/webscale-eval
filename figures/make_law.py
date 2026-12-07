"""Fig. 2: the per-query law with the 5% sample indexed and the EVT extrapolation past it, vs the
homogeneous model (left); the per-query hardness histogram at 100M with its power-law fit (right).
DINOv3 on ILIAS.
Needs RESULTS/map_law/ilias_dinov3.npz, RESULTS/hardness/ilias_dinov3_vitl16.npz and
RESULTS/ilias_full/dinov3_vitl16.npz (the 5% estimate).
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
    e = np.load(RESULTS / "ilias_full" / "dinov3_vitl16.npz", allow_pickle=True)
    evt5 = float(e["evt_map"])
    S = 5_000_000
    law, glob = np.array(d["law"], float), np.array(d["glob"], float)
    lawS = float(np.interp(S, g, law))
    sm, ex = g <= S, g >= S
    a = ax[0]
    a.axvspan(0, S, color="#dfeaf7", alpha=0.85, lw=0)
    a.axvline(S, color="#2471a3", ls="--", lw=1.3)
    a.plot(np.concatenate([g[sm], [S]]), np.concatenate([law[sm], [lawS]]), "k-", lw=2.3,
           label="per-query law (indexed)", zorder=3)
    a.plot(np.concatenate([[S], g[ex]]), np.concatenate([[lawS], law[ex]]), "k--", lw=2.3,
           label="EVT extrapolation", zorder=3)
    a.plot(g, glob, "r:", lw=2.0, label="homogeneous (single $x$) - fails", zorder=2)
    a.plot(M, true, "X", color="#1a1a1a", ms=15, mec="white", mew=1.0, label=f"true @100M = {true:.2f}", zorder=6)
    a.plot(M, evt5, "o", mfc="none", mec="#117A65", mew=2.4, ms=17, label=f"our estimate @5% = {evt5:.2f}", zorder=7)
    a.annotate("", xy=(0.985 * M, 0.30), xytext=(1.2e7, 0.44),
               arrowprops=dict(arrowstyle="-|>", color="#117A65", lw=2.4, connectionstyle="arc3,rad=-0.28"))
    a.text(5.4e7, 0.42, "predict 20$\\times$ ahead\n(never indexed)", color="#117A65", ha="center", va="top",
           fontsize=11, fontweight="bold")
    a.annotate("index 5%\n($\\leq$5M)", xy=(S, 0.55), xytext=(1.6e7, 0.70), color="#2471a3", ha="left", fontsize=11.5,
               arrowprops=dict(arrowstyle="->", color="#2471a3", lw=1.3))
    a.set_xlabel("number of distractors $N$")
    a.set_ylabel("mAP@1000")
    a.set_ylim(0, 1.03)
    a.set_xlim(-2e6, 1.05e8)
    a.set_title("A 5% sample predicts the 100M metric (DINOv3-L)", fontsize=12.5)
    a.legend(fontsize=9, loc="upper right", labelspacing=1.0, borderpad=0.8)
    a.grid(alpha=.25)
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
    ax[1].set_title(f"Per-query hardness: {1 - immune:.0%} resolved (immune = {immune:.2f})", fontsize=12.5)
    ax[1].legend(fontsize=10)
    print(f"power-law exponent alpha={alpha:.3f} (MLE, x >= {xmin:g}), immune={immune:.3f}")
    ax[1].grid(alpha=.25)
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "law.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "law.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'law.png'}")
