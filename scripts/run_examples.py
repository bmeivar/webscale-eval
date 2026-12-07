"""Table 11 (App. E) and the App. B regime statistics, DINOv3 on the paper's 5% sample (first 5M rows).
Per positive: sampled exceedances c, count hardness, recipe hardness, and the rank-first-only
variant (tail only when c = 0). Needs RESULTS/ilias_full/dinov3_vitl16.npz.

  python scripts/run_examples.py
Writes RESULTS/examples_dinov3.npz and prints the example rows.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, TOP_T, K_ILIAS, SAMPLE_ROWS, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, exceedance_counts, ap_law

BACKBONE = "dinov3_vitl16"


def pick(idx, ae, p):
    """Query at the p-th percentile of |err| within a regime."""
    order = idx[np.argsort(ae[idx])]
    return int(order[int(p * (len(order) - 1))])


def main(device="cuda"):
    z = np.load(RESULTS / "ilias_full" / f"{BACKBONE}.npz", allow_pickle=True)
    M, true_ap, xq_full = int(z["M"]), z["true_ap"], z["xq_full"]
    Q, qids, pos_sims, s_star = query_positives(BACKBONE, device)
    nq = len(pos_sims)
    sm = stream_distractors(Q, torch.tensor(s_star, device=device), shard_paths(BACKBONE), top_t=TOP_T,
                            max_rows=SAMPLE_ROWS, device=device, verbose=False)
    ts, S = sm["top_sims"], sm["M"]
    cnt = [exceedance_counts(ts[i], pos_sims[i]) for i in range(nq)]
    x_evt = [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)]
    x_first = [per_pos_hardness(ts[i], pos_sims[i], S, "evt", count_min=1) for i in range(nq)]
    x_cnt = [c / S for c in cnt]
    ap_evt = np.array([ap_law(pos_sims[i], x_evt[i], M, K_ILIAS) for i in range(nq)])
    ap_first = np.array([ap_law(pos_sims[i], x_first[i], M, K_ILIAS) for i in range(nq)])
    ap_cnt = np.array([ap_law(pos_sims[i], x_cnt[i], M, K_ILIAS) for i in range(nq)])
    tm = true_ap.mean()
    print(f"true mAP@100M {tm:.4f} | recipe {ap_evt.mean():.4f} ({ap_evt.mean() - tm:+.4f}) | "
          f"rank-first-only {ap_first.mean():.4f} ({ap_first.mean() - tm:+.4f}) | count {ap_cnt.mean():.4f} ({ap_cnt.mean() - tm:+.4f})")
    allc = np.concatenate(cnt)
    best = np.array([c[0] for c in cnt])
    print(f"positives: c=0 {np.mean(allc == 0):.2f}  1-4 {np.mean((allc >= 1) & (allc < 5)):.2f}  >=5 {np.mean(allc >= 5):.2f}")
    print(f"best positives: c=0 {np.mean(best == 0):.2f}  1-4 {np.mean((best >= 1) & (best < 5)):.2f}  >=5 {np.mean(best >= 5):.2f}")
    never = np.array([x[0] == 0 for x in xq_full])
    print(f"c=0 queries never outranked at 100M: {never[best == 0].mean():.2f}")

    err = ap_evt - true_ap
    ae = np.abs(err)
    regimes = [("c>=5", np.where(best >= 5)[0], [("median", 0.5), ("95th pct", 0.95)]),
               ("1<=c<=4", np.where((best >= 1) & (best < 5))[0], [("median", 0.5), ("95th pct", 0.95)]),
               ("c=0", np.where(best == 0)[0], [("median", 0.5), ("90th pct", 0.9)])]
    rows = []
    for name, idx, picks in regimes:
        for label, p in picks:
            rows.append((f"{name}, {label}", pick(idx, ae, p)))
    zero = np.where(best == 0)[0]
    rows.append(("c=0, largest under-prediction", int(zero[np.argmin(err[zero])])))
    rows.append(("c=0, largest over-prediction", int(zero[np.argmax(err[zero])])))
    print(f"\n{'regime':32s} {'query':>5s} {'n_q':>4s} {'c':>5s} {'true rank':>9s} {'pred rank':>9s} {'true AP':>7s} {'pred AP':>7s} {'err':>7s}")
    for label, i in rows:
        tr = 1 + int(round(xq_full[i][0] * M))
        pr = 1 + int(round(x_evt[i][0] * M))
        print(f"{label:32s} {i:5d} {len(pos_sims[i]):4d} {cnt[i][0]:5d} {tr:9,d} {pr:9,d} "
              f"{true_ap[i]:7.3f} {ap_evt[i]:7.3f} {err[i]:+7.3f}")
    np.savez(RESULTS / "examples_dinov3.npz", qids=np.array(qids, dtype=object),
             pos_sims=np.array(pos_sims, dtype=object), cnt=np.array(cnt, dtype=object),
             x_count=np.array(x_cnt, dtype=object), x_evt=np.array(x_evt, dtype=object),
             x_rank_first=np.array(x_first, dtype=object), xq_full=xq_full, true_ap=true_ap,
             ap_evt=ap_evt, ap_rank_first=ap_first, ap_count=ap_cnt, M=M, S=S)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args().device)
