"""Tables 10 and 11: a uniform 5% sample from a near-duplicate-clustered gallery.

The gallery G' is the real 100M pool with seed rows replicated c times (c in {2, 5, 10}). Seeds
are either a random half of the rows (R) or the hardest 1% (H: rows whose maximum cosine to any
query exceeds tau, the 99th percentile of that maximum on shard 0). Copy j of a seed row gets the
score s + N(0, sigma^2) per query, clamped at 1; the same jittered value enters the exact truth and
the sample. sigma = 0 gives exact copies (Table 11). The truth is the exact mAP@1000 on G' from
weighted counts above each positive; the sample is a genuine uniform 5% of G' (each copy enters
independently by a deterministic hash), in three disjoint bins. The estimate extrapolates to
M' = M + (c - 1) * n_seed.

  python scripts/run_clustered_gallery.py --backbone dinov3_vitl16 --sigma 0.0100
Writes RESULTS/dup/<backbone>_dupgallery_<sigma>.json.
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
from webscale_eval.config import RESULTS, TOP_T, K_ILIAS, EMPTY_SCORE, shard_paths
from webscale_eval.hashing import crc32_hash
from webscale_eval.ilias import query_positives
from webscale_eval.estimator import per_pos_hardness, ap_law

CS = [2, 5, 10]
P_SAMPLE = 0.05
NB = 3
HARD_FRAC = 0.01
RAND_FRAC = 0.5
CHUNK = 200_000


def mix(h, j):
    """splitmix64 of (row hash, copy index) -> uniform [0, 1), independent across j."""
    with np.errstate(over="ignore"):
        z = h + np.uint64(j) * np.uint64(0x9E3779B97F4A7C15)
        z ^= z >> np.uint64(30)
        z *= np.uint64(0xBF58476D1CE4E5B9)
        z ^= z >> np.uint64(27)
        z *= np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def read_chunk(feats, s, e, device):
    return F.normalize(torch.from_numpy(feats[s:e].astype(np.float32)).to(device), dim=-1)


def main(backbone, sigma, device):
    t0 = time.time()
    Qk, _, pos_sims, _ = query_positives(backbone, device)
    nq = len(pos_sims)
    pmax = max(len(p) for p in pos_sims)
    Ppad = torch.full((nq, pmax), float("inf"), device=device)
    for i, p in enumerate(pos_sims):
        Ppad[i, :len(p)] = torch.from_numpy(p.copy()).to(device)
    shards = shard_paths(backbone)
    missing = [p.name for p in shards if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shards missing, first {missing[0]}")

    def count_above(sub):
        return sub.shape[1] - torch.searchsorted(sub.sort(1).values, Ppad, right=True)

    with h5py.File(shards[0], "r") as f:
        feats = f["features"]
        n = feats.shape[0]
        rm = np.concatenate([(Qk @ read_chunk(feats, s, min(s + CHUNK, n), device).T).max(0).values.cpu().numpy()
                             for s in range(0, n, CHUNK)])
    tau = float(np.quantile(rm, 1.0 - HARD_FRAC))
    print(f"{backbone} sigma={sigma} nq={nq} tau={tau:.4f}", flush=True)

    KINDS = ["R", "H"]
    JMAX = max(CS)
    VARIANTS = [("base", 1)] + [(kd, c) for kd in KINDS for c in CS]
    tops = {v: [torch.full((nq, TOP_T), EMPTY_SCORE, device=device) for _ in range(NB)] for v in VARIANTS}
    Ssz = {v: [0] * NB for v in VARIANTS}
    cnt_all = torch.zeros((nq, pmax), dtype=torch.int64, device=device)
    cnt_copy = {kd: [torch.zeros((nq, pmax), dtype=torch.int64, device=device) for _ in range(JMAX)] for kd in KINDS}
    n_rows = 0
    n_seed = {kd: 0 for kd in KINDS}
    gen = torch.Generator(device=device)

    for si, sp in enumerate(shards):
        with h5py.File(sp, "r") as f:
            h = crc32_hash(f["index"][:])
            seedR = mix(h, 1000) < RAND_FRAC
            U = np.stack([mix(h, j) for j in range(JMAX)], 1)
            binof = np.where(U < NB * P_SAMPLE, np.floor(U / P_SAMPLE), -1).astype(np.int8)
            feats = f["features"]
            n = feats.shape[0]
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                D = read_chunk(feats, s, e, device)
                sims = Qk @ D.T
                del D
                seed = {"R": torch.from_numpy(seedR[s:e]).to(device), "H": sims.max(0).values > tau}
                cnt_all += count_above(sims)
                n_rows += e - s
                bo = torch.from_numpy(binof[s:e]).to(device)
                base_cols = [sims[:, bo[:, 0] == b] for b in range(NB)]
                copy_cols = {kd: [[[] for _ in range(JMAX)] for _ in range(NB)] for kd in KINDS}
                for kd in KINDS:
                    n_seed[kd] += int(seed[kd].sum())
                for j in range(1, JMAX):
                    gen.manual_seed((si * 1000 + s // CHUNK) * 16 + j)
                    jit = (sims + sigma * torch.randn(sims.shape, generator=gen, device=device)).clamp_(max=1.0)
                    for kd in KINDS:
                        mk = seed[kd]
                        if not bool(mk.any()):
                            continue
                        cnt_copy[kd][j] += count_above(jit[:, mk])
                        for b in range(NB):
                            mb = mk & (bo[:, j] == b)
                            if bool(mb.any()):
                                copy_cols[kd][b][j].append(jit[:, mb])
                    del jit
                for b in range(NB):
                    for (kd, c) in VARIANTS:
                        cols = [base_cols[b]]
                        for j in range(1, c):
                            cols += copy_cols[kd][b][j]
                        tops[(kd, c)][b] = torch.cat([tops[(kd, c)][b]] + cols, 1).topk(TOP_T, 1).values
                        Ssz[(kd, c)][b] += sum(x.shape[1] for x in cols)
                del sims, base_cols, copy_cols
        if si % 10 == 0 or si == len(shards) - 1:
            print(f"  shard {si:3d}/{len(shards)} rows={n_rows:,} seedR={n_seed['R']:,} seedH={n_seed['H']:,} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    cnt_all = cnt_all.cpu().numpy()
    cnt_copy = {kd: [x.cpu().numpy() for x in cnt_copy[kd]] for kd in KINDS}
    res = {"backbone": backbone, "sigma": sigma, "tau": tau, "n_rows": n_rows, "n_seed": n_seed,
           "hard_frac": HARD_FRAC, "rand_frac": RAND_FRAC, "p_sample": P_SAMPLE, "bins": NB, "cs": CS, "variants": []}
    for (kd, c) in VARIANTS:
        if c == 1:
            cw, Mp = cnt_all, n_rows
        else:
            cw, Mp = cnt_all + sum(cnt_copy[kd][j] for j in range(1, c)), n_rows + (c - 1) * n_seed[kd]
        true_v = float(np.mean([ap_law(pos_sims[i], cw[i, :len(pos_sims[i])] / Mp, Mp, K_ILIAS) for i in range(nq)]))
        v = {"kind": kd, "c": c, "M": int(Mp), "true": true_v, "bins": []}
        for b in range(NB):
            tb, S = tops[(kd, c)][b].cpu().numpy(), Ssz[(kd, c)][b]
            tb.sort(axis=1)
            tb = tb[:, ::-1].copy()
            est_evt = float(np.mean([ap_law(pos_sims[i], per_pos_hardness(tb[i], pos_sims[i], S, "evt"), Mp, K_ILIAS) for i in range(nq)]))
            est_cnt = float(np.mean([ap_law(pos_sims[i], per_pos_hardness(tb[i], pos_sims[i], S, "count"), Mp, K_ILIAS) for i in range(nq)]))
            v["bins"].append(dict(b=b, S=S, est_evt=est_evt, est_cnt=est_cnt, err_evt=est_evt - true_v, err_cnt=est_cnt - true_v))
        ee = [x["err_evt"] for x in v["bins"]]
        v["mean_err_evt"] = float(np.mean(ee))
        v["max_abs_err_evt"] = float(np.max(np.abs(ee)))
        v["mean_err_cnt"] = float(np.mean([x["err_cnt"] for x in v["bins"]]))
        res["variants"].append(v)
        print(f"  {kd:>4s} c={c:2d}: M'={Mp:,} true={true_v:.4f} EVT err " + " ".join(f"{x:+.4f}" for x in ee) +
              f" | mean {v['mean_err_evt']:+.4f} max|.| {v['max_abs_err_evt']:.4f} | count mean {v['mean_err_cnt']:+.4f}", flush=True)

    out = RESULTS / "dup"
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"{backbone}_dupgallery_{sigma:.4f}.json"
    json.dump(res, open(name, "w"), indent=2)
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.sigma, a.device)
