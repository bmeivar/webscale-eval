"""Fig. 4: GLDv2 (DINOv3-L): the law on the index pool (left) and the recovery of the official
mAP@100 from a 5% sample (right). Needs RESULTS/gldv2/dinov3_vitl16.npz.
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, FIGS

if __name__ == "__main__":
    m = np.load(RESULTS / "gldv2" / "dinov3_vitl16.npz")
    est = json.loads(str(m["estimates"]))
    g = np.clip(np.array(m["grid"], float), 1, None)
    M, S, tmap = int(m["M"]), int(m["S"]), float(m["true_map"])
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(g, m["law"], "ko-", lw=2, ms=5, label="measured mAP")
    ax[0].plot(g, m["glob"], "^:", color="#c0392b", lw=2, label="homogeneous (single $x$)")
    ax[0].plot(M, tmap, "*", color="#f1c40f", ms=18, mec="black", mew=0.7, label=f"true @full = {tmap:.2f}")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("number of index distractors $N$")
    ax[0].set_ylabel("mAP@100")
    ax[0].set_title("Law holds (DINOv3-L, GLDv2 index)", fontsize=12)
    ax[0].legend(fontsize=10)
    ax[0].grid(alpha=.25, which="both")
    ax[1].axhline(tmap, color="k", ls="-", lw=1.6, label=f"true mAP@100 = {tmap:.3f}")
    ax[1].plot([0], [est["count"]], "v", color="#c0392b", ms=13, label="count (over-predicts)")
    ax[1].plot([0], [est["EVT"]], "*", color="#2ca02c", ms=18, label="EVT (ours)")
    ax[1].vlines(0, min(est["EVT"], tmap), est["count"], color="0.6", lw=1.2, zorder=0)
    ax[1].set_xticks([0])
    ax[1].set_xticklabels(["mAP@100"])
    ax[1].set_xlim(-0.6, 0.6)
    ax[1].set_ylabel("metric @ full index pool")
    ax[1].set_title(f"Recovery from 5% sample ({S:,}/{M:,})", fontsize=12)
    ax[1].legend(fontsize=9, loc="center right")
    ax[1].grid(alpha=.25, axis="y")
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "gldv2.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "gldv2.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'gldv2.png'}  true {tmap:.3f} count {est['count']:.3f} EVT {est['EVT']:.3f}")
