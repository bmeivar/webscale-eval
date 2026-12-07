"""App. D, the large descriptor component of the pool: on shard 0 (1M uniform rows) the rows with at
least 500 partners at cosine > 0.98, their cosine to the component centroid, and the share of the
remaining rows with a near-exact partner (cosine > 0.999). Member indices are saved so the sets can
be compared across backbones.

  python scripts/run_giant_cluster.py --backbone dinov3_vitl16
Writes RESULTS/giant/<backbone>.json and <backbone>_members.npy.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, feat_dir
from webscale_eval.ilias import load_hdf5_features

THR = 0.98
THR_EXACT = 0.999
MIN_PARTNERS = 500
BLK = 2048


def partner_counts(Fh, thr, colmask=None):
    N = Fh.shape[0]
    cnt = torch.zeros(N, dtype=torch.int32, device=Fh.device)
    for i0 in range(0, N, BLK):
        m = (Fh[i0:i0 + BLK] @ Fh.T) > thr
        if colmask is not None:
            m &= colmask[None, :]
        cnt[i0:i0 + BLK] = m.sum(1, dtype=torch.int32)
    return cnt


def main(backbone, device):
    feats, names = load_hdf5_features(feat_dir(backbone) / "features_distractors_00000.hdf5")
    Fh = feats.half().to(device)
    N = Fh.shape[0]
    cnt = partner_counts(Fh, THR) - 1
    members = cnt >= MIN_PARTNERS
    outside = ~members
    cnt_exact = partner_counts(Fh, THR_EXACT, colmask=outside)
    cnt_exact[outside] -= 1
    outside_rate = float(((cnt_exact > 0) & outside).sum() / max(int(outside.sum()), 1))
    Mm = Fh[members].float()
    centroid = F.normalize(Mm.mean(0, keepdim=True), dim=-1)
    cos_c = (Mm @ centroid.T).squeeze(1)
    idx = members.nonzero().squeeze(1).cpu().numpy()
    res = {"backbone": backbone, "N": N, "giant_members": int(members.sum()), "giant_frac": float(members.sum() / N),
           "members_cos_to_centroid": {"min": float(cos_c.min()), "median": float(cos_c.median()), "mean": float(cos_c.mean())},
           "outside_giant_rows_with_near_exact_partner_frac": outside_rate,
           "example_members": [names[i] for i in idx[:5]]}
    out = RESULTS / "giant"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{backbone}_members.npy", idx)
    (out / f"{backbone}.json").write_text(json.dumps(res, indent=2))
    print(f"{NAMES[backbone]}: {res['giant_members']:,} members ({100 * res['giant_frac']:.2f}%), "
          f"median cosine to centroid {res['members_cos_to_centroid']['median']:.3f}, "
          f"near-exact partner rate outside {100 * outside_rate:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
