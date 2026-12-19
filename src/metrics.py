"""Avaliação comum aos oito modelos, na escala original de cada alvo."""
import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2

TAUS = np.arange(1, 20) / 20
P10, P50, P90 = (np.flatnonzero(TAUS == t)[0] for t in (0.1, 0.5, 0.9))


def crps(y, q):
    """CRPS aproximado por observação na grelha uniforme P05, …, P95."""
    y, q = np.asarray(y), np.asarray(q)
    if y.ndim != 1 or q.shape != (len(y), len(TAUS)):
        raise ValueError("É necessário um vetor de observações e 19 quantis por linha.")
    if not np.isfinite(q).all() or not np.isfinite(y).all() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("Os dados devem ser finitos e os quantis não decrescentes.")
    r = y[:, None] - q
    return 2 * np.maximum(TAUS * r, (TAUS - 1) * r).mean(axis=1)


def scores(y, q):
    y = np.asarray(y)
    low, high = q[:, P10], q[:, P90]
    width = high - low
    miss = np.maximum(0, np.maximum(low - y, y - high))
    return {"CRPS": crps(y, q).mean(), "PICP (%)": 100 * (miss == 0).mean(),
            "MPIW": width.mean(), "IS": (width + 10 * miss).mean()}


def bootstrap(diff, index, repeats=2000):
    """IC percentil da diferença emparelhada, mantendo os sensores do dia juntos."""
    groups, days = index.normalize().factorize()
    sums = np.bincount(groups, weights=diff)
    counts = np.bincount(groups)
    draws = np.random.default_rng(0).integers(len(days), size=(repeats, len(days)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(means, [0.025, 0.975])


def coverage_tests(y, q):
    """Valores p de Kupiec e Christoffersen para uma única série horária."""
    def loglik(n0, n1, p=None):
        if n0 + n1 == 0:
            return 0.0
        if p is None:
            p = n1 / (n0 + n1)
        return xlogy(n0, 1 - p) + xlogy(n1, p)

    miss = ((y.to_numpy() < q[:, P10]) | (y.to_numpy() > q[:, P90])).astype(int)
    n0, n1 = np.bincount(miss, minlength=2)
    uc = 2 * (loglik(n0, n1) - loglik(n0, n1, 0.2))
    adjacent = np.diff(y.index) == np.timedelta64(1, "h")
    states = (2 * miss[:-1] + miss[1:])[adjacent]
    a, b, c, d = np.bincount(states, minlength=4)
    ind = 2 * (loglik(a, b) + loglik(c, d) - loglik(a+c, b+d))
    return chi2.sf(max(0, uc), 1), chi2.sf(max(0, ind), 1)


def reserve(y, q):
    return 10 * (q[:, P90] - q[:, P50]) + 300 * np.maximum(y - q[:, P90], 0)


def purchase(y, amount, shortage, surplus=10):
    return shortage * np.maximum(y - amount, 0) + surplus * np.maximum(amount - y, 0)
