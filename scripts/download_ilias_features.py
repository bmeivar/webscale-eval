"""Download the official ILIAS features (queries, positives, 100 distractor shards) for the five
backbones into ILIAS_FEATURES/<server folder>/. Resumable; files are checked against the server's
Content-Length.

  python scripts/download_ilias_features.py [backbone ...]
"""
import sys
import socket
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import BACKBONES, SHARD_FILES, AUX_FILES, feat_dir, feature_url

socket.setdefaulttimeout(120)
N_WORKERS = 4


def remote_size(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl else None
    except Exception:
        return None


def fetch(url, path, expected):
    if path.exists() and expected and path.stat().st_size >= expected:
        return "exists"
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, str(path))
            if not expected or path.stat().st_size >= expected:
                return "downloaded"
            path.unlink(missing_ok=True)
        except Exception as e:
            path.unlink(missing_ok=True)
            if attempt == 4:
                return f"FAILED: {e}"
            time.sleep(5 * (attempt + 1))
    return "FAILED: size mismatch"


def download(backbone):
    d = feat_dir(backbone)
    d.mkdir(parents=True, exist_ok=True)
    files = AUX_FILES + SHARD_FILES
    jobs = [(feature_url(backbone, fn), d / fn, remote_size(feature_url(backbone, fn))) for fn in files]
    print(f"[{backbone}] {len(files)} files -> {d}", flush=True)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futs = {pool.submit(fetch, u, p, e): p.name for u, p, e in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            if not st.startswith(("exists", "downloaded")) or n % 10 == 0:
                print(f"  [{n}/{len(files)}] {futs[fut]}: {st}", flush=True)


if __name__ == "__main__":
    for bb in (sys.argv[1:] or list(BACKBONES)):
        download(bb)
