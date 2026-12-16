import numpy as np


def picp(y, lower, upper):
    """Proporção de observações dentro do intervalo fechado."""
    return ((y >= lower) & (y <= upper)).mean()


def pinball(y, Q, taus):
    """Pinball de cada quantil, pela ordem de `taus`."""
    y = np.asarray(y, dtype=float)[:, None]
    Q = np.asarray(Q, dtype=float)
    taus = np.asarray(taus, dtype=float)[None, :]
    d = y - Q
    return np.maximum(taus * d, (taus - 1) * d).mean(axis=0)


def interval_score(y, inferior, superior, alpha=0.2):
    """Interval score de Winkler: pune bandas largas E falhas de cobertura."""
    y = np.asarray(y, dtype=float)
    lo = np.asarray(inferior, dtype=float)
    hi = np.asarray(superior, dtype=float)
    return float(
        np.mean(
            (hi - lo)
            + (2.0 / alpha) * np.maximum(lo - y, 0.0)
            + (2.0 / alpha) * np.maximum(y - hi, 0.0)
        )
    )


def quantile_crossing_rate(Q):
    """Fracao de linhas com pelo menos um quantil fora de ordem."""
    Q = np.asarray(Q, dtype=float)
    return float((np.diff(Q, axis=1) < 0).any(axis=1).mean())


def calibration(y, predictions):
    """Empirical fraction at or below each predicted quantile."""
    return (np.asarray(y)[:, None] <= predictions).mean(axis=0)
