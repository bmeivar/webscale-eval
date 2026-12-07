"""Table 12: per-query error of the fixed 5% estimate by regime. Queries are binned by
n_exp = x_best * S, the expected number of sampled distractors above the best positive (S = 5M).
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_worst_queries.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, SAMPLE_ROWS

if __name__ == "__main__":
    print(f"{'backbone':8s} {'frac n_exp<1':>12s} {'err share':>10s} {'max|err| n_exp>=5':>18s} {'bias AP>=0.9':>13s} "
          f"{'bias AP in [.01,.1)':>20s} {'median|err|':>12s} {'p90|err|':>9s}")
    for bb in ORDER:
        z = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        ta = z["true_ap"]
        err = z["evt_apq"] - ta
        ae = np.abs(err)
        nexp = np.array([np.min(x) for x in z["xq_full"]]) * SAMPLE_ROWS
        lt1, ge5 = nexp < 1, nexp >= 5
        print(f"{NAMES[bb]:8s} {lt1.mean():12.2f} {ae[lt1].sum() / ae.sum():10.2f} {ae[ge5].max():18.3f} "
              f"{err[ta >= 0.9].mean():+13.3f} {err[(ta >= 0.01) & (ta < 0.1)].mean():+20.3f} "
              f"{np.median(ae):12.4f} {np.quantile(ae, 0.9):9.3f}")
