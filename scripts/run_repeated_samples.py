"""App. C, twenty disjoint samples: for each ILIAS backbone, K disjoint blocks of the stream at
several sample fractions (block i starts at i * M // K). Per block: the tail-aware estimate, the
naive evaluate-at-S value, the count estimate, and whether the block's own query-bootstrap
interval covers the true 100M mAP. Also the Kendall tau of the five-backbone ranking per block.
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_repeated_samples.py [backbone ...]
Writes RESULTS/repeated_samples.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, TOP_T, K_ILIAS, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_law
from webscale_eval.bootstrap import query_bootstrap

FRACS = [(0.005, 12), (0.01, 12), (0.02, 12), (0.05, 20)]
HEAD = "0.05"


def block(Q, sst, shards, pos_sims, skip, n, M, device):
    sm = stream_distractors(Q, sst, shards, top_t=TOP_T, max_rows=n, skip_rows=skip, device=device, verbose=False)
    ts = sm["top_sims"]
    nq = len(pos_sims)
    h_evt = [per_pos_hardness(ts[i], pos_sims[i], n, "evt") for i in range(nq)]
    h_cnt = [per_pos_hardness(ts[i], pos_sims[i], n, "count") for i in range(nq)]
    evt_apq = np.array([ap_law(pos_sims[i], h_evt[i], M, K_ILIAS) for i in range(nq)])
    naive = float(np.mean([ap_law(pos_sims[i], h_cnt[i], n, K_ILIAS) for i in range(nq)]))
    count = float(np.mean([ap_law(pos_sims[i], h_cnt[i], M, K_ILIAS) for i in range(nq)]))
    return evt_apq, naive, count


def run(bb, device):
    d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
    M, true_map, h = int(d["M"]), float(d["true_map"]), float(d["h"])
    Q, _, pos_sims, s_star = query_positives(bb, device)
    sst = torch.tensor(s_star, device=device)
    shards = shard_paths(bb)
    print(f"\n{NAMES[bb]}: true {true_map:.4f}  h {h:.4f}  M {M:,}", flush=True)
    sweep = {}
    for frac, K in FRACS:
        n, stride = int(frac * M), M // K
        assert n <= stride
        evt, naive, count, cover_ci = [], [], [], []
        for i in range(K):
            t0 = time.time()
            apq, pn, pc = block(Q, sst, shards, pos_sims, i * stride, n, M, device)
            lo, hi = query_bootstrap(apq, B=1000, seed=i)
            evt.append(float(apq.mean()))
            naive.append(pn)
            count.append(pc)
            cover_ci.append(bool(lo <= true_map <= hi))
            print(f"  frac {frac:.3f} block {i:2d}: EVT {evt[-1]:.4f} ({evt[-1] - true_map:+.4f}) "
                  f"CI [{lo:.3f},{hi:.3f}] naive {pn:.4f} count {pc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        err = np.array(evt) - true_map
        sweep[f"{frac}"] = dict(frac=frac, n=n, K=K, evt=evt, naive=naive, count=count, cover_ci=cover_ci,
                                mean_signed=float(err.mean()), mae=float(np.abs(err).mean()),
                                std=float(np.std(evt, ddof=1)), worst_abs=float(np.abs(err).max()),
                                cover_h=float(np.mean(np.abs(err) <= h)), cover_own_ci=float(np.mean(cover_ci)))
        s = sweep[f"{frac}"]
        print(f"  == frac {frac:.3f}: bias {s['mean_signed']:+.4f}  MAE {s['mae']:.4f}  sd {s['std']:.4f}  "
              f"worst {s['worst_abs']:.4f}  within h {s['cover_h']:.2f}  own-CI coverage {s['cover_own_ci']:.2f}", flush=True)
    return dict(backbone=bb, M=M, true_map=true_map, h=h, top_t=TOP_T, sweep=sweep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("backbones", nargs="*", default=ORDER)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = RESULTS / "repeated_samples.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for bb in a.backbones:
        res[bb] = run(bb, a.device)
        out.write_text(json.dumps(res, indent=2))
    have = [b for b in ORDER if b in res]
    if len(have) >= 3:
        true = [res[b]["true_map"] for b in have]
        Kb = min(len(res[b]["sweep"][HEAD]["evt"]) for b in have)
        taus = [float(kendalltau([res[b]["sweep"][HEAD]["evt"][i] for b in have], true).correlation) for i in range(Kb)]
        res["_ranking"] = dict(backbones=have, mean_tau=float(np.mean(taus)), taus=taus,
                               exact_order=int(sum(t == 1.0 for t in taus)), K=Kb)
        out.write_text(json.dumps(res, indent=2))
        print(f"\nranking at 5%: mean Kendall tau {np.mean(taus):.3f}, exact order in {res['_ranking']['exact_order']}/{Kb} blocks")
