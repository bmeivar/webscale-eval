"""Fig. 5 and App. B (i): predicted mAP@100M vs sample size S for DINOv3 on ILIAS with the 95%
query-bootstrap band. Sizes below 30k are the App. B diagnostic and are not plotted.
Needs RESULTS/ilias_full/dinov3_vitl16.npz (run_ilias_full.py).

  python scripts/run_sensitivity.py
Writes RESULTS/sensitivity_dinov3.npz and FIGS/sensitivity.png.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, FIGS, TOP_T, K_ILIAS, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_law
from webscale_eval.bootstrap import noise_halfwidth

BACKBONE = "dinov3_vitl16"
SIZES = [5_000, 10_000, 30_000, 50_000, 100_000, 300_000, 1_000_000, 3_000_000, 5_000_000]
PLOTTED = [30_000, 100_000, 300_000, 1_000_000, 3_000_000, 5_000_000]


def main(device="cuda"):
    d = np.load(RESULTS / "ilias_full" / f"{BACKBONE}.npz", allow_pickle=True)
    true_ap, M = d["true_ap"], int(d["M"])
    true_map, h = float(true_ap.mean()), noise_halfwidth(true_ap)
    Q, _, pos_sims, s_star = query_positives(BACKBONE, device)
    nq = len(pos_sims)
    sst = torch.tensor(s_star, device=device)
    rng = np.random.default_rng(0)
    rows = []
    for S in SIZES:
        sm = stream_distractors(Q, sst, shard_paths(BACKBONE), top_t=TOP_T, max_rows=S, device=device, verbose=False)
        ts, Sx = sm["top_sims"], sm["M"]
        apq = np.array([ap_law(pos_sims[i], per_pos_hardness(ts[i], pos_sims[i], Sx, "evt"), M, K_ILIAS) for i in range(nq)])
        lo, hi = np.percentile([apq[rng.integers(0, nq, nq)].mean() for _ in range(500)], [2.5, 97.5])
        rows.append((Sx, float(apq.mean()), lo, hi))
        print(f"S={Sx:,}: mAP@100M {apq.mean():.3f} [{lo:.3f},{hi:.3f}]  err {apq.mean() - true_map:+.3f}", flush=True)
    Ss, est, lo, hi = map(np.array, zip(*rows))
    np.savez(RESULTS / "sensitivity_dinov3.npz", S=Ss, est=est, lo=lo, hi=hi, true_map=true_map, h=h)

    m = np.isin(Ss, PLOTTED)
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.axhspan(true_map - h, true_map + h, color="#fdebd0", alpha=0.9, lw=0, label="metric noise")
    ax.axhline(true_map, color="k", ls="--", lw=1.6, label=f"true @100M = {true_map:.3f}")
    ax.fill_between(Ss[m], lo[m], hi[m], color="#16a085", alpha=.25, label="95% query CI")
    ax.plot(Ss[m], est[m], "o-", color="#16a085", lw=2, label="predicted @100M (EVT)")
    ax.set_xscale("log")
    ax.set_xlabel("sample size $S$ (# distractors)")
    ax.set_ylabel("mAP@1000 @100M")
    ax.set_title("Predicted mAP@100M vs. sample size (DINOv3-L)")
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, which="both")
    plt.tight_layout()
    fig.savefig(FIGS / "sensitivity.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "sensitivity.pdf", bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args().device)
