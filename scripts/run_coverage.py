"""App. C, twenty disjoint samples by hash: the pool is split into 20 bins by a hash of the
distractor file name, each bin (about 5% of the pool) gives its own tail-aware estimate and its
own query-bootstrap interval, and the interval is checked against the true mAP@100M. Reports
coverage, per-bin bias, worst error and the interval half-widths.
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_coverage.py --backbone dinov3_vitl16
Writes RESULTS/coverage/<backbone>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, TOP_T, K_ILIAS, EMPTY_SCORE, shard_paths
from webscale_eval.hashing import basename_bins
from webscale_eval.ilias import query_positives
from webscale_eval.estimator import per_pos_hardness, ap_law

NBIN = 20
B = 2000
CHUNK = 200_000


def main(backbone, device):
    d = np.load(RESULTS / "ilias_full" / f"{backbone}.npz", allow_pickle=True)
    true_map, M = float(d["true_map"]), int(d["M"])
    Q, _, pos_sims, _ = query_positives(backbone, device)
    nq = len(pos_sims)
    shards = shard_paths(backbone)
    missing = [p.name for p in shards if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shards missing, first {missing[0]}")
    tops = [torch.full((nq, TOP_T), EMPTY_SCORE, device=device) for _ in range(NBIN)]
    size = [0] * NBIN
    t0 = time.time()
    for si, sp in enumerate(shards):
        with h5py.File(sp, "r") as f:
            bins = basename_bins(f["index"][:], NBIN)
            feats = f["features"]
            n = feats.shape[0]
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                D = F.normalize(torch.from_numpy(feats[s:e].astype(np.float32)).to(device), dim=-1)
                sims = Q @ D.T
                bc = torch.from_numpy(bins[s:e]).to(device)
                for bi in range(NBIN):
                    m = bc == bi
                    if bool(m.any()):
                        tops[bi] = torch.cat([tops[bi], sims[:, m]], 1).topk(TOP_T, 1).values
                        size[bi] += int(m.sum())
                del D, sims
        if si % 20 == 0 or si == len(shards) - 1:
            print(f"  shard {si:3d}/{len(shards)} bin0={size[0]:,} ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(0)
    rows = []
    for bi in range(NBIN):
        tb = tops[bi].cpu().numpy()
        tb.sort(axis=1)
        tb = tb[:, ::-1].copy()
        S = size[bi]
        apq = np.array([ap_law(pos_sims[i], per_pos_hardness(tb[i], pos_sims[i], S, "evt"), M, K_ILIAS) for i in range(nq)])
        lo, hi = np.percentile([apq[rng.integers(0, nq, nq)].mean() for _ in range(B)], [2.5, 97.5])
        rows.append(dict(bin=bi, S=S, est=float(apq.mean()), lo=float(lo), hi=float(hi),
                         hw=float((hi - lo) / 2), cover=bool(lo <= true_map <= hi)))
        print(f"  bin {bi:2d}: S={S:,} est {rows[-1]['est']:.4f} CI [{lo:.4f},{hi:.4f}] cover {rows[-1]['cover']}", flush=True)
    est = np.array([r["est"] for r in rows])
    hws = [r["hw"] for r in rows]
    res = dict(backbone=backbone, true=true_map, NBIN=NBIN, B=B, coverage=sum(r["cover"] for r in rows),
               est_mean=float(est.mean()), est_sd=float(est.std(ddof=1)), bias=float(est.mean() - true_map),
               worst_abs_err=float(np.abs(est - true_map).max()), median_hw=float(np.median(hws)),
               min_hw=float(min(hws)), max_hw=float(max(hws)), bins=rows)
    out = RESULTS / "coverage"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{backbone}.json").write_text(json.dumps(res, indent=2))
    print(f"{NAMES[backbone]}: coverage {res['coverage']}/{NBIN}  bias {res['bias']:+.4f}  worst {res['worst_abs_err']:.4f}  "
          f"median half-width {res['median_hw']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
