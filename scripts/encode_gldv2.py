"""Extract GLDv2 index or query features for one backbone into a resumable memmap.

  python scripts/encode_gldv2.py --backbone dinov3_vitl16 --split index
  python scripts/encode_gldv2.py --backbone pe_core_336 --split query
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval import gldv2 as G

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--split", choices=["index", "query"], required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    G.FEATS.mkdir(parents=True, exist_ok=True)
    if a.split == "index":
        paths = [G.id2path("index", i) for i in G.index_ids()]
    else:
        qids, _ = G.queries_and_positives()
        paths = [G.id2path("test", q) for q in qids]
    print(f"{a.backbone} {a.split}: {len(paths)} images", flush=True)
    G.encode(paths, G.mmap_path(a.split, a.backbone), a.backbone, a.device)
