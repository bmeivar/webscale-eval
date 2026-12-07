"""Extract INSTRE gallery and query-crop features in the ILIAS feature space.

  python scripts/encode_instre.py --backbone dinov3_vitl16
  python scripts/encode_instre.py --backbone siglip_384 --ilias-repo /path/to/ILIAS/feature_extraction
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.instre import encode_instre

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--ilias-repo", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    gf, qf, pos = encode_instre(a.backbone, a.device, a.ilias_repo)
    print(f"{a.backbone}: gallery {tuple(gf.shape)}, queries {tuple(qf.shape)}")
