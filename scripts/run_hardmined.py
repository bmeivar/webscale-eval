"""App. C, non-uniform sample: the official hard-mined mini-ILIAS pool (5M distractors) fed to the
unchanged estimator, next to a uniform control (the first five shards, about 5M rows). Both predict
the true mAP@100M of RESULTS/ilias_full/<backbone>.npz. The mini-ILIAS list has one distractor
file name per line (mini_ids.txt of the ILIAS release).

  python scripts/run_hardmined.py --backbone dinov3_vitl16 --mini-ids /path/to/mini_ids.txt
Writes RESULTS/hardmined/<backbone>.json.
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
from webscale_eval.ilias import query_positives
from webscale_eval.estimator import per_pos_hardness, ap_exact, map_law

CHUNK = 200_000


def masked_pass(Q, shards, mask_fn, device):
    """Top-T scores over the rows of the shards that mask_fn(ids) selects."""
    nq = Q.shape[0]
    top = torch.full((nq, TOP_T), EMPTY_SCORE, device=device)
    S, t0 = 0, time.time()
    for si, sp in enumerate(shards):
        with h5py.File(sp, "r") as f:
            mask = mask_fn(f["index"][:])
            feats = f["features"]
            n = feats.shape[0]
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                mc = mask[s:e]
                if not mc.any():
                    continue
                D = F.normalize(torch.from_numpy(feats[s:e][mc].astype(np.float32)).to(device), dim=-1)
                top = torch.cat([top, Q @ D.T], 1).topk(TOP_T, 1).values
                S += int(D.shape[0])
        if si % 20 == 0 or si == len(shards) - 1:
            print(f"  shard {si:3d}/{len(shards)} rows={S:,} ({time.time() - t0:.0f}s)", flush=True)
    ts = top.cpu().numpy()
    ts.sort(axis=1)
    return ts[:, ::-1].copy(), S


def evaluate(ts, S, pos_sims, M, true_map, tag):
    nq = len(pos_sims)
    naive = float(np.mean([ap_exact(ts[i], pos_sims[i], K_ILIAS) for i in range(nq)]))
    cnt = map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], S, "count") for i in range(nq)], M, K_ILIAS)
    evt = map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)], M, K_ILIAS)
    print(f"{tag} (S={S:,}): naive {naive:.4f} ({naive - true_map:+.4f})  count {cnt:.4f} ({cnt - true_map:+.4f})  "
          f"EVT {evt:.4f} ({evt - true_map:+.4f})", flush=True)
    return dict(tag=tag, Sx=S, true=true_map, naive=naive, count=cnt, EVT=evt)


def main(backbone, mini_ids, device):
    d = np.load(RESULTS / "ilias_full" / f"{backbone}.npz", allow_pickle=True)
    true_map, M = float(d["true_map"]), int(d["M"])
    Q, _, pos_sims, _ = query_positives(backbone, device)
    shards = shard_paths(backbone)
    missing = [p.name for p in shards if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shards missing, first {missing[0]}")
    mini = set(l.strip().encode() for l in open(mini_ids))
    print(f"{NAMES[backbone]}: true mAP@100M {true_map:.4f}, {len(mini):,} mini-ILIAS ids", flush=True)
    res = {"backbone": backbone, "true_map": true_map}
    ts, S = masked_pass(Q, shards[:5], lambda ids: np.ones(len(ids), bool), device)
    res["uniform"] = evaluate(ts, S, pos_sims, M, true_map, "uniform control (first five shards)")
    in_mini = lambda ids: np.fromiter((x.rsplit(b"/", 1)[-1] in mini for x in ids), bool, len(ids))
    ts, S = masked_pass(Q, shards, in_mini, device)
    res["hardmined"] = evaluate(ts, S, pos_sims, M, true_map, "hard-mined mini-ILIAS")
    out = RESULTS / "hardmined"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{backbone}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--mini-ids", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.mini_ids, a.device)
