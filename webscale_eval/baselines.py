"""Baseline estimators compared against in Tab. 4 and Sec. 5."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit, minimize_scalar
from scipy.special import exp1
from scipy.stats import genpareto
from .estimator import real_scores, per_pos_hardness, MIN_EXCESSES, Q_THRESHOLD


def _tail_window(N, R, tail_decades):
    N = np.asarray(N, float)
    R = np.asarray(R, float)
    lg = np.log10(np.clip(N, 1, None))
    keep = (N > 0) & (lg >= lg[N > 0].max() - tail_decades)
    return N, R, lg, keep


def loglinear_fit(N_grid, R_grid, N_target, tail_decades=2.0):
    N, R, lg, keep = _tail_window(N_grid, R_grid, tail_decades)
    if keep.sum() < 2:
        keep = N > 0
    a, b = np.polyfit(lg[keep], R[keep], 1)
    return float(a * np.log10(N_target) + b)


def logquad_fit(N_grid, R_grid, N_target, tail_decades=2.0):
    N, R, lg, keep = _tail_window(N_grid, R_grid, tail_decades)
    if keep.sum() < 3:
        keep = N > 0
    return float(np.polyval(np.polyfit(lg[keep], R[keep], 2), np.log10(N_target)))


def powerlaw_fit(N_grid, R_grid, N_target):
    N = np.asarray(N_grid, float)
    R = np.asarray(R_grid, float)
    m = N > 0

    def pw(n, a, b, c):
        return a * np.power(n, -b) + c

    try:
        p, _ = curve_fit(pw, N[m], R[m], p0=[0.3, 0.1, 0.4], bounds=([0, 0, 0], [1, 1, 1]), maxfev=20000)
        return float(pw(N_target, *p))
    except Exception:
        return float(R[m][-1])


def loguniform_fit(N_grid, R_grid, N_target):
    """Survival model of Cor. 1: w_imm + w_c [E1(Na) - E1(Nb)] / ln(b/a)."""
    N = np.asarray(N_grid, float)
    R = np.asarray(R_grid, float)
    m = N > 0

    def surv(n, w_imm, w_c, la, lb):
        a, b = 10.0 ** la, 10.0 ** lb
        return w_imm + w_c * (exp1(n * a) - exp1(n * b)) / np.log(b / a)

    try:
        p, _ = curve_fit(surv, N[m], R[m], p0=[0.5, 0.4, -7.5, -3.0],
                         bounds=([0, 0, -9, -5.5], [1, 1, -5.5, -1.5]), maxfev=40000)
        return float(surv(N_target, *p))
    except Exception:
        return float(R[m][-1])


def spline_fit(N_grid, R_grid, N_target):
    """Monotone PCHIP spline of the measured curve in log N, extrapolated."""
    f = PchipInterpolator(np.log10(np.clip(N_grid, 1, None)), R_grid, extrapolate=True)
    return float(np.clip(f(np.log10(N_target)), 0, 1))


def weibull_endpoint_params(top_row, S, q=Q_THRESHOLD, min_tail=MIN_EXCESSES, endpoint=1.0):
    """GPD tail with the right endpoint pinned at the cosine ceiling: sigma = -xi (endpoint - u),
    a single free shape xi < 0 fit by maximum likelihood."""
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
    span = endpoint - u
    if span <= 0:
        return None
    zeta = tail.size / S

    def nll(xi):
        sigma = -xi * span
        if sigma <= 0:
            return 1e18
        lp = genpareto.logpdf(tail, xi, loc=0.0, scale=sigma)
        return -lp.sum() if np.all(np.isfinite(lp)) else 1e18

    xi = float(minimize_scalar(nll, bounds=(-3.0, -1e-3), method="bounded").x)
    return float(u), xi, float(-xi * span), float(zeta)


def weibull_endpoint_hardness(top_row, pos_sims, S):
    params = weibull_endpoint_params(top_row, S)
    if params is None:
        return per_pos_hardness(top_row, pos_sims, S, "count")
    return per_pos_hardness(top_row, pos_sims, S, "evt", params=params)


def betabinom_hardness(sample_tops, pos_sims, S):
    """Empirical-Bayes Beta prior on hardness, fit by moments on the counts; posterior mean."""
    Ks = [per_pos_hardness(sample_tops[i], pos_sims[i], S, "count") * S for i in range(len(pos_sims))]
    Kall = np.concatenate(Ks)
    mu, var = Kall.mean(), Kall.var()
    p = mu / S
    denom = S * p * (1 - p)
    if denom <= 0 or var <= 0:
        a, b = mu + 1e-6, S - mu + 1e-6
    else:
        rho = np.clip((var / denom - 1) / (S - 1), 1e-6, 1 - 1e-6)
        s = (1 - rho) / rho
        a, b = p * s, (1 - p) * s
    return [(K + a) / (S + a + b) for K in Ks]
