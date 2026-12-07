"""Mean prediction and spread over random sample draws at several sample sizes, all five ILIAS
backbones. The 5M entry is the estimate marker of Fig. 1. Each draw is a contiguous block at a
random offset of the stream (one seed-0 generator shared across backbones in DEFAULT_ORDER); 5 draws
below 2M rows, 3 above.
Needs RESULTS/ilias_full/<backbone>.npz.

  python scripts/run_sample_size_draws.py [backbone ...]
Writes RESULTS/sample_size_draws/<backbone>.npz.
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, TOP_T, K_ILIAS, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, map_law

GRID = [50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000]
DEFAULT_ORDER = ["dinov2_vitl14", "dinov3_vitl16", "pe_core_336", "siglip_384", "siglip2_512"]
rng = np.random.default_rng(0)


def predict(Q, sst, shards, pos_sims, n, M, device):
    skip = int(rng.integers(0, max(1, M - n)))
    sm = stream_distractors(Q, sst, shards, top_t=TOP_T, max_rows=n, skip_rows=skip, device=device, verbose=False)
    ts = sm["top_sims"]
    return map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], n, "evt") for i in range(len(pos_sims))], M, K_ILIAS)


def main(backbones, device="cuda"):
    out = RESULTS / "sample_size_draws"
    out.mkdir(parents=True, exist_ok=True)
    for bb in backbones:
        d = np.load(RESULTS / "ilias_full" / f"{bb}.npz", allow_pickle=True)
        M, true_map = int(d["M"]), float(d["true_map"])
        Q, _, pos_sims, s_star = query_positives(bb, device)
        sst = torch.tensor(s_star, device=device)
        shards = shard_paths(bb)
        mean_pred, sigma = [], []
        for n in GRID:
            B = 5 if n < 2_000_000 else 3
            t0 = time.time()
            preds = [predict(Q, sst, shards, pos_sims, n, M, device) for _ in range(B)]
            mean_pred.append(float(np.mean(preds)))
            sigma.append(float(np.std(preds)))
            print(f"{NAMES[bb]} n={n:>9,}: pred {mean_pred[-1]:.3f}  sd {sigma[-1]:.4f}  "
                  f"(B={B}, {time.time() - t0:.0f}s)", flush=True)
        np.savez(out / f"{bb}.npz", grid=GRID, mean_pred=mean_pred, sigma=sigma, true_map=true_map)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_ORDER)
