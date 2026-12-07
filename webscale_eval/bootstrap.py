"""Query-bootstrap interval and the metric's own noise half-width."""
import numpy as np


def query_bootstrap(per_query, B=3000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(per_query, float)
    n = len(v)
    means = np.array([v[rng.integers(0, n, n)].mean() for _ in range(B)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def noise_halfwidth(per_query):
    v = np.asarray(per_query, float)
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
