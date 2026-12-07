"""App. C, matched tail-model ablation on ILIAS: on one uniform 5% sample (hash bin 0 of 20) the
per-positive hardness is computed four ways with every other step of the recipe unchanged: count,
the GPD tail (ours), a Weibull tail with the endpoint pinned at the cosine ceiling, and the
Beta-Binomial shrinkage. Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_weibull_ablation.py --backbone dinov3_vitl16
Writes RESULTS/weibull/<backbone>.json.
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
from webscale_eval.estimator import per_pos_hardness, map_law
from webscale_eval.baselines import weibull_endpoint_hardness, betabinom_hardness

NBIN = 20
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
    top = torch.full((nq, TOP_T), EMPTY_SCORE, device=device)
    S, t0 = 0, time.time()
    for si, sp in enumerate(shards):
        with h5py.File(sp, "r") as f:
            sel = basename_bins(f["index"][:], NBIN) == 0
            feats = f["features"]
            n = feats.shape[0]
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                m = sel[s:e]
                if not m.any():
                    continue
                D = F.normalize(torch.from_numpy(feats[s:e][m].astype(np.float32)).to(device), dim=-1)
                top = torch.cat([top, Q @ D.T], 1).topk(TOP_T, 1).values
                S += int(m.sum())
        if si % 20 == 0 or si == len(shards) - 1:
            print(f"  shard {si:3d}/{len(shards)} S={S:,} ({time.time() - t0:.0f}s)", flush=True)
    ts = top.cpu().numpy()
    ts.sort(axis=1)
    ts = ts[:, ::-1].copy()

    hardness = {
        "count": [per_pos_hardness(ts[i], pos_sims[i], S, "count") for i in range(nq)],
        "EVT": [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)],
        "Weibull_endpoint1": [weibull_endpoint_hardness(ts[i], pos_sims[i], S) for i in range(nq)],
        "EB_BetaBinom": betabinom_hardness(ts, pos_sims, S),
    }
    res = {"backbone": backbone, "true": true_map, "S": S}
    for name, h in hardness.items():
        est = map_law(pos_sims, h, M, K_ILIAS)
        res[name] = {"est": est, "err": est - true_map, "abs": abs(est - true_map)}
        print(f"  {name:18s} {est:.4f} ({est - true_map:+.4f})", flush=True)
    out = RESULTS / "weibull"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{backbone}.json").write_text(json.dumps(res, indent=2))
    print(f"{NAMES[backbone]}: |err| EVT {res['EVT']['abs']:.4f}  Weibull {res['Weibull_endpoint1']['abs']:.4f}  "
          f"count {res['count']['abs']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
