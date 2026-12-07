"""GLDv2 index pool (Table 3, Table 5, Fig. 4). Per backbone: true mAP@100 at the full pool, the
per-query law and homogeneous curves, and every estimator from one uniform 5% sample (seed 0).
The retained top-T is 2000 on this pool (k=100).

  python scripts/run_gldv2.py [--backbones dinov3_vitl16 ...]
Writes RESULTS/gldv2/<backbone>.npz and prints the estimator MAE table.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER, K_GLDV2, SAMPLE_FRAC
from webscale_eval.gldv2 import load_pool
from webscale_eval.stream import stream_matrix
from webscale_eval.estimator import per_pos_hardness, ap_exact, map_law, map_curve
from webscale_eval import baselines as B

TOP_T_GLDV2 = 2000
ESTIMATORS = ["evaluate-at-S", "count", "log-linear", "log-quadratic", "power-law", "log-uniform",
              "spline", "Beta-Binomial", "Weibull-endpoint", "EVT"]


def run_backbone(backbone, device):
    I, Qa, pos_rows, valid, nonpos = load_pool(backbone, device)
    M = len(nonpos)
    pos_sims = [np.sort((Qa[i] @ I[pos_rows[i]].T).cpu().numpy())[::-1] for i in valid]
    Q = Qa[torch.tensor(valid, device=device)]
    sst = torch.tensor([ps[0] for ps in pos_sims], device=device)
    nq = len(pos_sims)

    top = stream_matrix(Q, sst, I, nonpos, TOP_T_GLDV2, device)["top_sims"]
    xq_full = [per_pos_hardness(top[i], pos_sims[i], M, "count") for i in range(nq)]
    true_map = float(np.mean([ap_exact(top[i], pos_sims[i], K_GLDV2) for i in range(nq)]))
    grid = np.unique(np.geomspace(1, M, 40).astype(int))
    law = map_curve(pos_sims, xq_full, grid, K_GLDV2)
    xbar = float(np.mean(np.concatenate(xq_full)))
    glob = map_curve(pos_sims, [np.full(len(p), xbar) for p in pos_sims], grid, K_GLDV2)

    rng = np.random.default_rng(0)
    S = int(SAMPLE_FRAC * M)
    ts = stream_matrix(Q, sst, I, rng.choice(nonpos, S, replace=False), TOP_T_GLDV2, device)["top_sims"]
    h_cnt = [per_pos_hardness(ts[i], pos_sims[i], S, "count") for i in range(nq)]
    h_evt = [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)]
    cnt_curve = map_curve(pos_sims, h_cnt, grid, K_GLDV2)
    ins = (grid <= S) & (grid > 0)
    Ng, Rg = grid[ins].astype(float), cnt_curve[ins]
    sgrid = np.unique(np.geomspace(1, S, 30).astype(int))
    est = {
        "evaluate-at-S": map_law(pos_sims, h_cnt, S, K_GLDV2),
        "count": map_law(pos_sims, h_cnt, M, K_GLDV2),
        "log-linear": B.loglinear_fit(Ng, Rg, M),
        "log-quadratic": B.logquad_fit(Ng, Rg, M),
        "power-law": B.powerlaw_fit(Ng, Rg, M),
        "log-uniform": B.loguniform_fit(Ng, Rg, M),
        "spline": B.spline_fit(sgrid, map_curve(pos_sims, h_cnt, sgrid, K_GLDV2), M),
        "Beta-Binomial": map_law(pos_sims, B.betabinom_hardness(ts, pos_sims, S), M, K_GLDV2),
        "Weibull-endpoint": map_law(pos_sims, [B.weibull_endpoint_hardness(ts[i], pos_sims[i], S) for i in range(nq)], M, K_GLDV2),
        "EVT": map_law(pos_sims, h_evt, M, K_GLDV2),
    }
    out = RESULTS / "gldv2"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{backbone}.npz", grid=grid, law=law, glob=glob, true_map=true_map, M=M, S=S,
             k=K_GLDV2, estimates=json.dumps(est))
    print(f"GLDv2/{NAMES[backbone]}: true {true_map:.3f}  " +
          "  ".join(f"{k} {v:.3f}" for k, v in est.items()), flush=True)
    del I, Qa
    torch.cuda.empty_cache()
    return true_map, est


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="*", default=ORDER)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    errs = {e: [] for e in ESTIMATORS}
    for bb in a.backbones:
        true_map, est = run_backbone(bb, a.device)
        for e in ESTIMATORS:
            errs[e].append(abs(est[e] - true_map))
    print("\nmAP@100 MAE over backbones")
    for e in ESTIMATORS:
        print(f"  {e:>17}: {np.mean(errs[e]):.3f}")
