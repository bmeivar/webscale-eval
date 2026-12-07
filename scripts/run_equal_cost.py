"""Table 7: at the same 5M indexing cost, evaluate on the subset (the AP law at N = 5M with the
realized hardness) vs predict the 100M value from it (the tail-aware estimate of Table 1).
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_equal_cost.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, K_ILIAS, SAMPLE_ROWS
from webscale_eval.estimator import map_law

if __name__ == "__main__":
    print(f"{'backbone':8s} {'eval-at-5M':>11s} {'EVT-at-5M':>10s} {'true@100M':>10s}")
    naive_err, evt_err = [], []
    for bb in ORDER:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        true, evt = float(d["true_map"]), float(d["evt_map"])
        naive = map_law(list(d["pos_sims"]), list(d["xq_full"]), SAMPLE_ROWS, K_ILIAS)
        naive_err.append(abs(naive - true))
        evt_err.append(abs(evt - true))
        print(f"{NAMES[bb]:8s} {naive:6.3f} ({naive - true:+.3f}) {evt:6.3f} ({evt - true:+.3f}) {true:10.3f}")
    print(f"mean |err|: evaluate-at-5M {np.mean(naive_err):.3f}, EVT-at-5M {np.mean(evt_err):.3f}")
