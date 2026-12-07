"""Table 9: near-duplicate statistics of the real pool and the score spread of near-duplicate
pairs. Shard 0 (1M uniform rows): all-pairs cosine, partner rates at several thresholds, cluster
sizes by union-find at 0.95, and the spread sigma of (s_i - s_j)/sqrt(2) over near-duplicate pairs
and all queries, overall and for pairs in a ranking's top 1%.

  python scripts/run_dup_stats.py --backbone dinov3_vitl16
Writes RESULTS/dup/<backbone>_neardup.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, feat_dir
from webscale_eval.ilias import load_hdf5_features

THRS = [0.90, 0.95, 0.98, 0.999]
PRIMARY = 0.95
BLK = 1024
MAXPAIRS = 100_000
TOPQ = 1000
GIANT = 1000


def stats(x):
    x = np.asarray(x).ravel()
    if x.size < 10:
        return None
    med = np.median(x)
    return {"n": int(x.size), "std": float(x.std()), "mad_std": float(np.median(np.abs(x - med)) * 1.4826),
            "p90_abs": float(np.quantile(np.abs(x), 0.9))}


def main(backbone, device):
    t0 = time.time()
    fd = feat_dir(backbone)
    Q = load_hdf5_features(fd / "features_image_queries.hdf5")[0].to(device)
    Fh = load_hdf5_features(fd / "features_distractors_00000.hdf5")[0].to(torch.float16).to(device)
    N = Fh.shape[0]
    S = Q.half() @ Fh.T
    thr_q = S.float().topk(TOPQ, dim=1).values[:, -1]
    thr_q2 = S.float().topk(10 * TOPQ, dim=1).values[:, -1]

    cnt = {t: torch.zeros(N, dtype=torch.int32, device=device) for t in THRS}
    pi, pj, pc = [], [], []
    ar = torch.arange(N, device=device)
    for i0 in range(0, N, BLK):
        i1 = min(i0 + BLK, N)
        G = Fh[i0:i1] @ Fh.T
        upper = ar[None, :i1] <= (i0 + torch.arange(i1 - i0, device=device))[:, None]
        G[:, :i1] = torch.where(upper, torch.tensor(-2.0, dtype=G.dtype, device=device), G[:, :i1])
        for t in THRS:
            m = G > t
            cnt[t][i0:i1] += m.sum(1, dtype=torch.int32)
            cnt[t] += m.sum(0, dtype=torch.int32)
        nz = (G > PRIMARY).nonzero()
        if nz.numel():
            pi.append(nz[:, 0] + i0)
            pj.append(nz[:, 1])
            pc.append(G[nz[:, 0], nz[:, 1]].float())
    pi = torch.cat(pi) if pi else torch.zeros(0, dtype=torch.long, device=device)
    pj = torch.cat(pj) if pj else torch.zeros(0, dtype=torch.long, device=device)
    pc = torch.cat(pc) if pc else torch.zeros(0, device=device)
    res = {"backbone": backbone, "N": N, "thresholds": THRS, "primary": PRIMARY, "n_pairs_primary": int(pi.numel()),
           "row_rate_with_partner": {str(t): float((cnt[t] > 0).float().mean()) for t in THRS},
           "exact_dup_rate_0.999": float((cnt[0.999] > 0).float().mean())}
    print("rows with a partner: " + " ".join(f"@{t} {100 * res['row_rate_with_partner'][str(t)]:.2f}%" for t in THRS), flush=True)

    if pi.numel():
        par = np.arange(N)

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for a, b in zip(pi.cpu().numpy(), pj.cpu().numpy()):
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
        roots = np.fromiter((find(i) for i in range(N)), np.int64, N)
        sizes_full = np.bincount(roots)
        size_of_row = sizes_full[roots]
        sizes = sizes_full[sizes_full >= 2]
        res["clusters"] = {"top5_sizes": sorted(sizes.tolist(), reverse=True)[:5], "n_clusters": int(sizes.size),
                           "mean_size": float(sizes.mean()), "max_size": int(sizes.max()),
                           "frac_rows_in_clusters_gt1000": float((size_of_row > GIANT).mean()),
                           "frac_rows_in_cluster_ge": {str(k): float(sizes[sizes >= k].sum() / N) for k in (2, 3, 5, 10, 100)}}
        print(f"largest clusters at {PRIMARY}: {res['clusters']['top5_sizes']}", flush=True)

        sor = torch.from_numpy(size_of_row).to(device)
        keep = (sor[pi] <= GIANT) & (sor[pj] <= GIANT)
        pi, pj, pc = pi[keep], pj[keep], pc[keep]
        res["n_pairs_excl_giant"] = int(pi.numel())
        if pi.numel() > MAXPAIRS:
            sel = torch.randperm(pi.numel(), device=device, generator=torch.Generator(device=device).manual_seed(0))[:MAXPAIRS]
            pi, pj, pc = pi[sel], pj[sel], pc[sel]
        del Fh
        torch.cuda.empty_cache()
        si, sj = S[:, pi].float(), S[:, pj].float()
        dd = ((si - sj) / np.sqrt(2.0)).cpu().numpy()
        mx = torch.maximum(si, sj)
        hard = (mx >= thr_q[:, None]).cpu().numpy()
        hard2 = (mx >= thr_q2[:, None]).cpu().numpy()
        pc = pc.cpu()
        res["spread"] = {"all": stats(dd), "hard_top1000": stats(dd[hard]), "hard_top1pct": stats(dd[hard2]), "by_cos": {}}
        for lo, hi in [(0.95, 0.97), (0.97, 0.99), (0.99, 1.01)]:
            m = ((pc >= lo) & (pc < hi)).numpy()
            if m.any():
                res["spread"]["by_cos"][f"{lo}-{min(hi, 1.0)}"] = {"all": stats(dd[:, m]), "hard": stats(dd[:, m][hard[:, m]])}
        print(f"spread all {res['spread']['all']['std']:.4f}  hard top1% {res['spread']['hard_top1pct']['std']:.4f}", flush=True)

    out = RESULTS / "dup"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{backbone}_neardup.json", "w"), indent=2)
    print(f"wrote {out / f'{backbone}_neardup.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
