"""Tables 9, 10 and 11 from the outputs of run_dup_stats.py and run_clustered_gallery.py.
Exact copies are the sigma = 0 runs; the near-duplicate runs use the measured sigma of each
backbone (the "hard top 1%" spread reported by run_dup_stats.py).

  python scripts/summarize_dup.py
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import RESULTS, NAMES, ORDER

VARS = [("base", 1), ("R", 2), ("R", 5), ("R", 10), ("H", 2), ("H", 5), ("H", 10)]
LABEL = {("base", 1): "no clusters", ("R", 2): "random 50% x2", ("R", 5): "random 50% x5", ("R", 10): "random 50% x10",
         ("H", 2): "hardest 1% x2", ("H", 5): "hardest 1% x5", ("H", 10): "hardest 1% x10"}
D = RESULTS / "dup"


def load_gallery(backbone, exact):
    files = sorted(glob.glob(str(D / f"{backbone}_dupgallery_*.json")))
    runs = [json.loads(Path(f).read_text()) for f in files]
    runs = [r for r in runs if (r["sigma"] == 0) == exact]
    return runs[-1] if runs else None


def table(title, exact):
    res = {bb: load_gallery(bb, exact) for bb in ORDER}
    res = {bb: r for bb, r in res.items() if r}
    if not res:
        return
    print(f"\n{title}  (true | EVT mean err / max|err| over 3 bins | count mean err)")
    print(f"{'gallery':16s}" + "".join(f"{NAMES[bb]:>30s}" for bb in res) + "   max|EVT|")
    for key in VARS:
        cells, mx = [], 0.0
        for bb, r in res.items():
            v = next(v for v in r["variants"] if (v["kind"], v["c"]) == key)
            mx = max(mx, v["max_abs_err_evt"])
            cells.append(f"{v['true']:.3f} {v['mean_err_evt']:+.3f}/{v['max_abs_err_evt']:.3f} "
                         f"{v['mean_err_cnt']:+.3f}")
        print(f"{LABEL[key]:16s}" + "".join(f"{c:>30s}" for c in cells) + f"   {mx:.3f}")


if __name__ == "__main__":
    nd = {bb: json.loads((D / f"{bb}_neardup.json").read_text()) for bb in ORDER if (D / f"{bb}_neardup.json").exists()}
    if nd:
        print("Near-duplicate statistics of the real pool (1M uniform rows)")
        print(f"{'backbone':9s} {'>=1 @0.90':>9s} {'@0.95':>7s} {'@0.98':>7s} {'@0.999':>7s} {'largest':>8s} "
              f"{'next':>6s} {'sigma all':>10s} {'sigma hard':>11s}")
        for bb, d in nd.items():
            r, c, sp = d["row_rate_with_partner"], d["clusters"], d["spread"]
            hard = (sp.get("hard_top1pct") or sp["all"])["std"]
            print(f"{NAMES[bb]:9s} {100 * r['0.9']:8.1f}% {100 * r['0.95']:6.1f}% {100 * r['0.98']:6.1f}% "
                  f"{100 * r['0.999']:6.1f}% {c['top5_sizes'][0]:8,d} {c['top5_sizes'][1]:6d} "
                  f"{sp['all']['std']:10.4f} {hard:11.4f}")
    table("Near-duplicates at the measured sigma", exact=False)
    table("Exact copies (sigma = 0)", exact=True)
