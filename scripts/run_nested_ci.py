"""Table 6: nested bootstrap folding distractor-sample and tail-fit noise into the query interval.
Per backbone, K=8 disjoint 5M blocks of the stream are each refit; every bootstrap iteration picks
a block at random and resamples the queries. Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_nested_ci.py
Writes RESULTS/nested_ci.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, TOP_T, K_ILIAS, SAMPLE_ROWS, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_law

TABLE_ORDER = ["dinov3_vitl16", "dinov2_vitl14", "siglip_384", "siglip2_512", "pe_core_336"]
K_BLOCKS = 8
NBOOT = 4000


def main(device="cuda"):
    rows = []
    print(f"{'backbone':>8} | {'true':>5} | {'point':>5} | query-only 95%  | full 95%        | cover | sigma_D")
    for bb in TABLE_ORDER:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        true, M = float(d["true_map"]), int(d["M"])
        Q, _, pos_sims, s_star = query_positives(bb, device)
        nq = len(pos_sims)
        sst = torch.tensor(s_star, device=device)
        draws = []
        for kk in range(K_BLOCKS):
            sm = stream_distractors(Q, sst, shard_paths(bb), top_t=TOP_T, max_rows=SAMPLE_ROWS,
                                    skip_rows=kk * SAMPLE_ROWS, device=device, verbose=False)
            ts, S = sm["top_sims"], sm["M"]
            he = [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)]
            draws.append(np.array([ap_law(pos_sims[i], he[i], M, K_ILIAS) for i in range(nq)]))
        draws = np.array(draws)
        per_draw = draws.mean(axis=1)
        point, sigma_d = float(per_draw.mean()), float(per_draw.std(ddof=1))
        rng = np.random.default_rng(0)
        qo = np.array([draws[0][rng.integers(0, nq, nq)].mean() for _ in range(NBOOT)])
        qlo, qhi = np.percentile(qo, [2.5, 97.5])
        rng2 = np.random.default_rng(1)
        full = np.array([draws[rng2.integers(0, K_BLOCKS)][rng2.integers(0, nq, nq)].mean() for _ in range(NBOOT)])
        flo, fhi = np.percentile(full, [2.5, 97.5])
        cover = bool(flo <= true <= fhi)
        rows.append((NAMES[bb], true, point, qlo, qhi, flo, fhi, cover, sigma_d))
        print(f"{NAMES[bb]:>8} | {true:.3f} | {point:.3f} | [{qlo:.3f},{qhi:.3f}] | [{flo:.3f},{fhi:.3f}] | "
              f"{'yes' if cover else 'no':>5} | {sigma_d:.4f}", flush=True)
    print(f"\ncoverage {sum(r[7] for r in rows)}/{len(rows)}, median sigma_D {np.median([r[8] for r in rows]):.4f}")
    np.savez(RESULTS / "nested_ci.npz", names=[r[0] for r in rows], true=[r[1] for r in rows],
             point=[r[2] for r in rows], qlo=[r[3] for r in rows], qhi=[r[4] for r in rows],
             flo=[r[5] for r in rows], fhi=[r[6] for r in rows], cover=[r[7] for r in rows],
             sigma_d=[r[8] for r in rows])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args().device)
