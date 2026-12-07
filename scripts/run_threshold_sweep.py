"""App. B threshold table: mAP@100M error over the five ILIAS backbones for the peaks-over-threshold
quantile q in {0.90, 0.95, 0.975, 0.99}, from the first 5% of the stream.
Needs RESULTS/ilias_full/<backbone>.npz for the true values.

  python scripts/run_threshold_sweep.py
Writes RESULTS/threshold_sweep.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, TOP_T, K_ILIAS, SAMPLE_FRAC, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, map_law

QS = [0.90, 0.95, 0.975, 0.99]


def main(device="cuda"):
    errs = {q: [] for q in QS}
    for bb in ORDER:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        true_map, M = float(d["true_map"]), int(d["M"])
        Q, _, pos_sims, s_star = query_positives(bb, device)
        nq = len(pos_sims)
        sm = stream_distractors(Q, torch.tensor(s_star, device=device), shard_paths(bb), top_t=TOP_T,
                                max_rows=int(SAMPLE_FRAC * M), device=device, verbose=False)
        ts, S = sm["top_sims"], sm["M"]
        line = f"{NAMES[bb]}: true {true_map:.3f}"
        for q in QS:
            pred = map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], S, "evt", q=q) for i in range(nq)], M, K_ILIAS)
            errs[q].append(abs(pred - true_map))
            line += f"  q={q}: {pred:.3f} ({abs(pred - true_map):.3f})"
        print(line, flush=True)
    print("\nthreshold q   MAE    max")
    for q in QS:
        print(f"{q:>11}   {np.mean(errs[q]):.3f}  {max(errs[q]):.3f}")
    np.savez(RESULTS / "threshold_sweep.npz", qs=QS, mae=[np.mean(errs[q]) for q in QS], maxe=[max(errs[q]) for q in QS])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args().device)
