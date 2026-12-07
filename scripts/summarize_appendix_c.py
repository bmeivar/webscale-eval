"""The App. C and App. D numbers that come from the hash-partition runs: the hard-mined mini-ILIAS
comparison, the twenty-bin coverage, the matched Weibull ablation, and the large descriptor
component (with its overlap across backbones). Reads RESULTS/{hardmined,coverage,weibull,giant}/.

  python scripts/summarize_appendix_c.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER


def load(kind):
    out = {}
    for bb in ORDER:
        p = RESULTS / kind / f"{bb}.json"
        if p.exists():
            out[bb] = json.loads(p.read_text())
    return out


if __name__ == "__main__":
    hm = load("hardmined")
    if hm:
        print("Hard-mined mini-ILIAS pool vs uniform control (EVT error vs true mAP@100M)")
        for bb, d in hm.items():
            u, h = d["uniform"], d["hardmined"]
            print(f"  {NAMES[bb]:8s} true {d['true_map']:.4f}  uniform {u['EVT'] - u['true']:+.4f}  "
                  f"hard-mined {h['EVT'] - h['true']:+.4f}  (count: uniform {u['count'] - u['true']:+.4f}, "
                  f"hard-mined {h['count'] - h['true']:+.4f})")

    cv = load("coverage")
    if cv:
        print("\nTwenty hash bins: own-interval coverage of the true mAP@100M")
        tot = 0
        for bb, d in cv.items():
            tot += d["coverage"]
            print(f"  {NAMES[bb]:8s} coverage {d['coverage']}/{d['NBIN']}  bias {d['bias']:+.4f}  "
                  f"worst {d['worst_abs_err']:.4f}  half-width median {d['median_hw']:.4f} [{d['min_hw']:.4f}, {d['max_hw']:.4f}]")
        print(f"  total {tot}/{sum(d['NBIN'] for d in cv.values())}, worst {max(d['worst_abs_err'] for d in cv.values()):.4f}")

    wb = load("weibull")
    if wb:
        print("\nMatched tail ablation, |err| on one 5% bin")
        cols = ["EVT", "Weibull_endpoint1", "count", "EB_BetaBinom"]
        for bb, d in wb.items():
            print(f"  {NAMES[bb]:8s} " + "  ".join(f"{c} {d[c]['abs']:.4f}" for c in cols))
        print("  mean     " + "  ".join(f"{c} {np.mean([d[c]['abs'] for d in wb.values()]):.4f}" for c in cols))

    gi = load("giant")
    if gi:
        print("\nLarge descriptor component on shard 0 (>= 500 partners at cosine > 0.98)")
        members = {}
        for bb, d in gi.items():
            p = RESULTS / "giant" / f"{bb}_members.npy"
            if p.exists():
                members[bb] = set(np.load(p).tolist())
            print(f"  {NAMES[bb]:8s} {d['giant_members']:,} rows ({100 * d['giant_frac']:.2f}%), median cosine to centroid "
                  f"{d['members_cos_to_centroid']['median']:.3f}, near-exact partner rate outside "
                  f"{100 * d['outside_giant_rows_with_near_exact_partner_frac']:.2f}%")
        if len(members) >= 2:
            jac = [len(members[a] & members[b]) / len(members[a] | members[b]) for a, b in combinations(members, 2)]
            core = set.intersection(*members.values())
            print(f"  membership overlap: pairwise Jaccard {min(jac):.2f}-{max(jac):.2f}, {len(core):,} rows in all backbones")
