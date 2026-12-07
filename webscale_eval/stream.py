"""Streaming passes over distractors: exceedance counts and per-query top-T scores."""
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from .config import EMPTY_SCORE


def _finish(m_q, top, off):
    out = {"m_q": m_q.cpu().numpy(), "M": off, "top_sims": None}
    if top is not None:
        t = top.cpu().numpy()
        t.sort(axis=1)
        out["top_sims"] = t[:, ::-1].copy()
    return out


def stream_distractors(Q, s_star, shard_paths, top_t=None, max_rows=None, skip_rows=0,
                       chunk=200_000, device="cuda", verbose=True):
    """Stream rows [skip_rows, skip_rows + max_rows) of the concatenated HDF5 shards.
    Q: (nq, d) L2-normed on device. s_star: (nq,) tensor on device.
    Returns m_q (distractors above s* per query), top_sims (nq, top_t) sorted descending
    or None, and M (rows streamed)."""
    nq = Q.shape[0]
    s_col = s_star.view(nq, 1)
    m_q = torch.zeros(nq, dtype=torch.int64, device=device)
    top = torch.full((nq, top_t), EMPTY_SCORE, device=device) if top_t else None
    off, to_skip = 0, int(skip_rows)
    for sp in shard_paths:
        if max_rows is not None and off >= max_rows:
            break
        sp = Path(sp)
        if not sp.exists():
            raise FileNotFoundError(sp)
        with h5py.File(sp, "r") as f:
            feats = f["features"]
            n = feats.shape[0]
            if to_skip >= n:
                to_skip -= n
                continue
            start, to_skip = to_skip, 0
            for s in range(start, n, chunk):
                e = min(s + chunk, n)
                if max_rows is not None:
                    e = min(e, s + max_rows - off)
                if e <= s:
                    break
                D = F.normalize(torch.from_numpy(feats[s:e].astype(np.float32)).to(device), dim=-1)
                sims = Q @ D.T
                m_q += (sims > s_col).sum(1)
                if top is not None:
                    top = torch.cat([top, sims], 1).topk(top_t, 1).values
                off += e - s
                del D, sims
        if verbose:
            print(f"  {sp.name}: {off:,} rows", flush=True)
    return _finish(m_q, top, off)


def stream_matrix(Q, s_star, pool, rows, top_t, device="cuda", chunk=None):
    """Same pass over an in-memory pool (n, d) restricted to the given row indices."""
    nq = Q.shape[0]
    M = len(rows)
    if chunk is None:
        chunk = int(min(200_000, max(2000, 3e8 / max(nq, 1))))
    s_col = s_star.view(nq, 1)
    m_q = torch.zeros(nq, dtype=torch.int64, device=device)
    top = torch.full((nq, top_t), EMPTY_SCORE, device=device)
    rows_t = torch.from_numpy(np.asarray(rows)).to(device)
    for s in range(0, M, chunk):
        sims = Q @ pool[rows_t[s:s + chunk]].T
        m_q += (sims > s_col).sum(1)
        top = torch.cat([top, sims], 1).topk(top_t, 1).values
    return _finish(m_q, top, M)
