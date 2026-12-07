"""Per-positive hardness estimators and the hardness-to-mAP map (Eq. 3, Tab. 1 of the paper)."""
import numpy as np
from scipy.stats import genpareto

XI_MIN, XI_MAX = -0.5, 0.0
Q_THRESHOLD = 0.95
MIN_EXCESSES = 50
COUNT_MIN = 5


def real_scores(top_row):
    """Retained scores of one query without the empty-slot padding."""
    return top_row[top_row > -2.0]


def evt_tail_params(top_row, S, q=Q_THRESHOLD, min_tail=MIN_EXCESSES):
    """Peaks-over-threshold GPD fit to one query's retained sampled scores.
    Returns (u, xi, sigma, zeta_u), or None when fewer than min_tail excesses exist."""
    sims = np.sort(real_scores(top_row))[::-1]
    if sims.size < min_tail:
        return None
    u = np.quantile(sims, q)
    tail = sims[sims > u] - u
    if tail.size < min_tail:
        u = np.quantile(sims, 0.90)
        tail = sims[sims > u] - u
    if tail.size < min_tail:
        return None
    zeta_u = tail.size / S
    try:
        xi, _, sigma = genpareto.fit(tail, floc=0.0)
    except Exception:
        return None
    if xi > XI_MAX:
        try:
            _, _, sigma = genpareto.fit(tail, fc=XI_MAX, floc=0.0)
        except Exception:
            pass
    xi = float(np.clip(xi, XI_MIN, XI_MAX))
    if sigma <= 0:
        return None
    return float(u), xi, float(sigma), float(zeta_u)


def exceedance_counts(top_row, pos_sims):
    ds = np.sort(real_scores(top_row))
    return ds.size - np.searchsorted(ds, np.asarray(pos_sims, float), side="right")


def per_pos_hardness(top_row, pos_sims, S, mode="evt", q=Q_THRESHOLD, count_min=COUNT_MIN, params=None):
    """Sampled hardness of each positive of one query.
    mode "count": c_j / S.
    mode "evt": count when c_j >= count_min, otherwise the fitted tail floored at the count.
    params overrides the GPD fit with a given (u, xi, sigma, zeta_u)."""
    ps = np.asarray(pos_sims, float)
    cnt = exceedance_counts(top_row, ps)
    x = cnt.astype(float) / S
    if mode != "evt":
        return x
    inv = np.where(cnt < count_min)[0]
    if inv.size == 0:
        return x
    if params is None:
        params = evt_tail_params(top_row, S, q=q)
    if params is None:
        return x
    u, xi, sigma, zeta = params
    for j in inv:
        if ps[j] > u:
            x[j] = max(zeta * float(genpareto.sf(ps[j] - u, xi, loc=0.0, scale=sigma)), x[j])
    return x


def ap_law(pos_sims, xq, N, k=1000):
    """AP@k at gallery size N from per-positive hardness: rank_j = j + N x_j."""
    n = len(pos_sims)
    if n == 0:
        return 0.0
    j = np.arange(1, n + 1)
    r = j + N * np.asarray(xq, float)
    m = r <= k
    return float((j[m] / r[m]).sum()) / min(k, n)


def ap_exact(top_row, pos_sims, k=1000):
    """Realized AP@k from the gallery's retained top scores (exact for ranks <= k when top_t >= k)."""
    n = len(pos_sims)
    if n == 0:
        return 0.0
    j = np.arange(1, n + 1)
    rank = j + exceedance_counts(top_row, pos_sims)
    m = rank <= k
    return float((j[m] / rank[m]).sum()) / min(k, n)


def map_law(pos_sims, hardness, N, k=1000):
    return float(np.mean([ap_law(pos_sims[i], hardness[i], N, k) for i in range(len(pos_sims))]))


def map_curve(pos_sims, hardness, grid, k=1000):
    return np.array([map_law(pos_sims, hardness, int(N), k) for N in grid])
