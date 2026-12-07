"""Per-query hardness at the full 100M pool (Fig. 2 right, immune fractions in Sec. 5):
x_q = m_q / M with m_q the exact number of distractors above the best positive. ILIAS and INSTRE
queries share the pool, so one pass serves both.

  python scripts/run_hardness_100m.py --backbone dinov3_vitl16
Writes RESULTS/hardness/{ilias,instre}_<backbone>.npz.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, shard_paths
from webscale_eval.ilias import query_positives
from webscale_eval.instre import instre_positives
from webscale_eval.stream import stream_distractors


def main(backbone, device):
    Qi, _, _, s_i = query_positives(backbone, device)
    Qn, _, s_n = instre_positives(backbone, device)
    ni = Qi.shape[0]
    Q = torch.cat([Qi, Qn], 0)
    s_star = torch.tensor(np.concatenate([s_i, s_n]), device=device)
    sm = stream_distractors(Q, s_star, shard_paths(backbone), top_t=None, chunk=100_000, device=device)
    M, m_q = sm["M"], sm["m_q"]
    out = RESULTS / "hardness"
    out.mkdir(parents=True, exist_ok=True)
    for name, xq in (("ilias", m_q[:ni] / M), ("instre", m_q[ni:] / M)):
        np.savez(out / f"{name}_{backbone}.npz", xq=xq, M=M, immune=(xq == 0).mean())
        print(f"{name}/{NAMES[backbone]}: M={M:,} immune {(xq == 0).mean():.3f}  resolved {(xq > 0).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.backbone, a.device)
