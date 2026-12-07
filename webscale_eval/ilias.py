"""ILIAS loaders: official HDF5 features and per-query positive scores."""
from collections import defaultdict
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from .config import feat_dir


def load_hdf5_features(path):
    with h5py.File(path, "r") as f:
        feats = F.normalize(torch.from_numpy(f["features"][:].astype(np.float32)), dim=-1)
        index = [s.decode() if isinstance(s, bytes) else s for s in f["index"][:]]
    return feats, index


def query_positives(backbone, device="cuda"):
    """Queries with at least one positive. Ground truth comes from the id prefix
    (<object>/query/..., <object>/pos/...), which matches the official ILIAS ground truth.
    Returns Q (nq, d) L2-normed on device, query ids, per-query positive scores sorted
    descending, and the best positive score s* per query."""
    fd = feat_dir(backbone)
    Qf, qids = load_hdf5_features(fd / "features_image_queries.hdf5")
    Pf, pids = load_hdf5_features(fd / "features_positives.hdf5")
    pos_by_obj = defaultdict(list)
    for j, pid in enumerate(pids):
        pos_by_obj[pid.split("/")[0]].append(j)
    Q, P = Qf.to(device), Pf.to(device)
    pos_sims, keep, kept = [], [], []
    for i, qid in enumerate(qids):
        idx = pos_by_obj.get(qid.split("/")[0], [])
        if not idx:
            continue
        pos_sims.append(np.sort((Q[i] @ P[idx].T).cpu().numpy())[::-1])
        keep.append(i)
        kept.append(qid)
    s_star = np.array([ps[0] for ps in pos_sims])
    return Q[torch.tensor(keep, device=device)], kept, pos_sims, s_star
