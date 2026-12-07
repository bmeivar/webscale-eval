"""Full-pool mAP(N) curves for Fig. 2 (ILIAS) and Fig. 3 left (INSTRE), DINOv3: the per-query
law, the homogeneous single-hardness curve, the true mAP@1000 at 100M, and the best-positive
hardness of every query.

  python scripts/run_map_law.py --dataset ilias|instre
Writes RESULTS/map_law/<dataset>_dinov3.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, TOP_T, K_ILIAS, shard_paths
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_exact, map_curve

BACKBONE = "dinov3_vitl16"


def main(dataset, device):
    if dataset == "ilias":
        from webscale_eval.ilias import query_positives
        Q, _, pos_sims, s_star = query_positives(BACKBONE, device)
    else:
        from webscale_eval.instre import instre_positives
        Q, pos_sims, s_star = instre_positives(BACKBONE, device)
    nq = len(pos_sims)
    full = stream_distractors(Q, torch.tensor(s_star, device=device), shard_paths(BACKBONE), top_t=TOP_T, device=device)
    M, top = full["M"], full["top_sims"]
    xq_full = [per_pos_hardness(top[i], pos_sims[i], M, "count") for i in range(nq)]
    true_map = float(np.mean([ap_exact(top[i], pos_sims[i], K_ILIAS) for i in range(nq)]))
    grid = np.unique(np.geomspace(1, M, 40).astype(int))
    law = map_curve(pos_sims, xq_full, grid, K_ILIAS)
    xbar = float(np.mean(np.concatenate(xq_full)))
    glob = map_curve(pos_sims, [np.full(len(p), xbar) for p in pos_sims], grid, K_ILIAS)
    x_q = np.array([x[0] for x in xq_full])
    out = RESULTS / "map_law"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{dataset}_dinov3.npz", grid=grid, law=law, glob=glob, x_q=x_q, true_map=true_map, M=M, k=K_ILIAS)
    print(f"{dataset}: M={M:,} true mAP@M {true_map:.3f}  law@M {law[-1]:.3f}  homogeneous@M {glob[-1]:.3f}  "
          f"immune {(x_q == 0).mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ilias", "instre"], default="ilias")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.dataset, a.device)
