"""Table 4: INSTRE queries against the ILIAS 100M pool, one backbone. True mAP@1000 from a full
pass (cached after the first run), tail-aware and count estimates from the first 5M rows.

  python scripts/run_instre.py --backbone dinov3_vitl16
Writes RESULTS/instre/<backbone>.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, TOP_T, K_ILIAS, SAMPLE_ROWS, shard_paths
from webscale_eval.instre import instre_positives
from webscale_eval.stream import stream_distractors
from webscale_eval.estimator import per_pos_hardness, ap_exact, map_law
from webscale_eval.bootstrap import noise_halfwidth


def main(backbone, device):
    Q, pos_sims, s_star = instre_positives(backbone, device)
    nq = len(pos_sims)
    sst = torch.tensor(s_star, device=device)
    shards = shard_paths(backbone)
    out = RESULTS / "instre"
    out.mkdir(parents=True, exist_ok=True)

    truth = out / f"{backbone}_truth.npz"
    if truth.exists():
        d = np.load(truth)
        true_ap, M = d["true_ap"], int(d["M"])
    else:
        full = stream_distractors(Q, sst, shards, top_t=TOP_T, device=device)
        M, top = full["M"], full["top_sims"]
        true_ap = np.array([ap_exact(top[i], pos_sims[i], K_ILIAS) for i in range(nq)])
        np.savez(truth, true_ap=true_ap, M=M)

    sample = stream_distractors(Q, sst, shards, top_t=TOP_T, max_rows=SAMPLE_ROWS, device=device, verbose=False)
    S, ts = sample["M"], sample["top_sims"]
    evt = map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], S, "evt") for i in range(nq)], M, K_ILIAS)
    cnt = map_law(pos_sims, [per_pos_hardness(ts[i], pos_sims[i], S, "count") for i in range(nq)], M, K_ILIAS)
    true_map = float(true_ap.mean())
    np.savez(out / f"{backbone}.npz", true_map=true_map, evt=evt, count=cnt, h=noise_halfwidth(true_ap), M=M, S=S)
    print(f"INSTRE/{NAMES[backbone]}: true {true_map:.3f}  EVT@5% {evt:.3f} ({evt - true_map:+.3f})  "
          f"count@5% {cnt:.3f} ({cnt - true_map:+.3f})  M={M:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
