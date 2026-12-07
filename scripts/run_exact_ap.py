"""App. C: plug-in prediction (expected ranks, Eq. 3) vs the expected AP under the Binomial model,
E[AP] = (1/min(k,n)) sum_j sum_{m=0}^{k-j} j/(j+m) P[K_j = m] with K_j ~ Poisson(N x_j), both
evaluated at the full-gallery hardness, against the realized mAP@100M.
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_exact_ap.py
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, K_ILIAS
from webscale_eval.estimator import ap_law


def expected_ap(xq, N, k):
    x = np.asarray(xq, float)
    n = len(x)
    if n == 0:
        return 0.0
    tot = 0.0
    for j in range(1, min(n, k) + 1):
        lam = N * x[j - 1]
        if lam < 1e-9:
            tot += 1.0
            continue
        m = np.arange(0, k - j + 1)
        tot += float(np.sum(poisson.pmf(m, lam) * (j / (j + m))))
    return tot / min(k, n)


if __name__ == "__main__":
    print(f"{'backbone':8s} {'true':>6s} {'plug-in':>8s} {'E[AP]':>8s} {'E[AP]-plug-in':>14s}")
    gaps = []
    for bb in ORDER:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        xq, pos, true, M = d["xq_full"], d["pos_sims"], float(d["true_map"]), int(d["M"])
        nq = len(pos)
        plug = float(np.mean([ap_law(np.atleast_1d(pos[i]), np.atleast_1d(xq[i]), M, K_ILIAS) for i in range(nq)]))
        exact = float(np.mean([expected_ap(np.atleast_1d(xq[i]), M, K_ILIAS) for i in range(nq)]))
        gaps.append(exact - plug)
        print(f"{NAMES[bb]:8s} {true:6.3f} {plug:8.3f} {exact:8.3f} {exact - plug:+14.4f}")
    print(f"\nE[AP] - plug-in: {min(gaps):+.4f} to {max(gaps):+.4f}")
