"""Table 1 and the per-query hardness release. One full pass over the ILIAS 100M pool for one
backbone: true mAP@1000, per-query AP, per-positive realized hardness; then the tail-aware
estimate from the first 5% of the stream (int(0.05 M) rows) with its query-bootstrap interval.

  python scripts/run_ilias_full.py --backbone dinov3_vitl16
Writes RESULTS/ilias_full/<backbone>.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, TOP_T, K_ILIAS, SAMPLE_FRAC, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_exact, ap_law
from webscale_eval.bootstrap import query_bootstrap, noise_halfwidth


def main(backbone, device):
    Q, qids, pos_sims, s_star = query_positives(backbone, device)
    nq = len(pos_sims)
    sst = torch.tensor(s_star, device=device)
    shards = shard_paths(backbone)

    full = stream_distractors(Q, sst, shards, top_t=TOP_T, device=device)
    M, top = full["M"], full["top_sims"]
    xq_full = [per_pos_hardness(top[i], pos_sims[i], M, "count") for i in range(nq)]
    true_ap = np.array([ap_exact(top[i], pos_sims[i], K_ILIAS) for i in range(nq)])
    lo, hi = query_bootstrap(true_ap, seed=0)

    sample = stream_distractors(Q, sst, shards, top_t=TOP_T, max_rows=int(SAMPLE_FRAC * M), device=device, verbose=False)
    S, ts = sample["M"], sample["top_sims"]
    h_evt = [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)]
    evt_apq = np.array([ap_law(pos_sims[i], h_evt[i], M, K_ILIAS) for i in range(nq)])
    elo, ehi = query_bootstrap(evt_apq, seed=1)

    out = RESULTS / "ilias_full"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{backbone}.npz",
             qids=np.array(qids, dtype=object), pos_sims=np.array(pos_sims, dtype=object),
             xq_full=np.array(xq_full, dtype=object), true_ap=true_ap, evt_apq=evt_apq,
             true_map=true_ap.mean(), evt_map=evt_apq.mean(), M=M, S=S, k=K_ILIAS,
             ci_lo=lo, ci_hi=hi, h=noise_halfwidth(true_ap), evt_lo=elo, evt_hi=ehi)
    print(f"{NAMES[backbone]}: true mAP@100M {true_ap.mean():.3f} [{lo:.3f},{hi:.3f}]  "
          f"EVT@5% {evt_apq.mean():.3f} [{elo:.3f},{ehi:.3f}]  M={M:,} S={S:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
