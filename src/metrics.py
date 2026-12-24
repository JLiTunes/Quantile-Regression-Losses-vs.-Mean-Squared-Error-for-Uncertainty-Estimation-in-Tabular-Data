"""Métricas probabilísticas, testes de cobertura, bootstrap e custos de decisão."""
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

# Grelha uniforme de 19 quantis: P05, P10, ..., P95.
TAUS = np.arange(1, 20) / 20
P10, P50, P90 = (int(np.flatnonzero(TAUS == t)[0]) for t in (0.1, 0.5, 0.9))


# --------------------------------------------------------------------------- #
# Qualidade dos quantis e dos intervalos de previsão
# --------------------------------------------------------------------------- #
def pinball(y, q) -> np.ndarray:
    """Perda pinball média nos 19 níveis por observação (≈ CRPS / 2)."""
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    if y.ndim != 1 or q.shape != (len(y), len(TAUS)):
        raise ValueError("É necessário um vetor de observações e 19 quantis por linha.")
    if not np.isfinite(q).all() or not np.isfinite(y).all() or (np.diff(q, axis=1) < -1e-9).any():
        raise ValueError("Os dados devem ser finitos e os quantis não decrescentes.")
    r = y[:, None] - q
    return np.maximum(TAUS * r, (TAUS - 1) * r).mean(axis=1)


def interval_scores(y, q) -> dict[str, float]:
    """Avalia o conjunto de quantis e o intervalo P10--P90 (Winkler com alpha = 0,2)."""
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    low, high = q[:, P10], q[:, P90]
    width = high - low
    miss = np.maximum(0.0, np.maximum(low - y, y - high))
    return {
        "pinball": float(pinball(y, q).mean()),
        "cob": float((miss == 0).mean()),
        "largura": float(width.mean()),
        # 2 / alpha = 10 para alpha = 0,2 (cobertura nominal de 80%).
        "winkler": float((width + 10.0 * miss).mean()),
    }


def crossing_rate(q) -> float:
    """Percentagem de observações com inversão entre quantis consecutivos."""
    return float(100.0 * (np.diff(np.asarray(q), axis=1) < -1e-9).any(axis=1).mean())


# --------------------------------------------------------------------------- #
# Inferência estatística: bootstrap por blocos e testes de cobertura
# --------------------------------------------------------------------------- #
def bootstrap_ci(diff, index, repeats: int = 2000, seed: int = 0) -> np.ndarray:
    """IC percentil a 95% reamostrando blocos inteiros (dias, ou meses nas urgências)."""
    groups, unique = index.normalize().factorize()
    diff = np.asarray(diff, dtype=float)
    sums = np.bincount(groups, weights=diff)
    counts = np.bincount(groups)
    draws = np.random.default_rng(seed).integers(len(unique), size=(repeats, len(unique)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(means, [0.025, 0.975])


def _loglik(n0: int, n1: int, p: float | None = None) -> float:
    if n0 + n1 == 0:
        return 0.0
    if p is None:
        p = n1 / (n0 + n1)
    return float(xlogy(n0, 1.0 - p) + xlogy(n1, p))


def _consecutive_pairs(index: pd.DatetimeIndex, miss: np.ndarray, freq: str, groups=None) -> np.ndarray:
    """Codifica pares consecutivos (t-1, t) em 0..3, sem cruzar fronteiras de grupo."""
    frame = pd.DataFrame({"t": index, "m": miss})
    frame["g"] = 0 if groups is None else np.asarray(groups)
    frame = frame.sort_values(["g", "t"])
    same_group = frame["g"].to_numpy()[1:] == frame["g"].to_numpy()[:-1]
    t_vals = frame["t"]
    if freq == "M":
        months = (t_vals.dt.year * 12 + t_vals.dt.month).to_numpy()
        adjacent = (np.diff(months) == 1) & same_group
    else:
        adjacent = (np.diff(t_vals.to_numpy()) == np.timedelta64(1, "h")) & same_group
    m = frame["m"].to_numpy()
    return (2 * m[:-1] + m[1:])[adjacent]


def coverage_tests(y: pd.Series, q, freq: str = "h", groups=None) -> tuple[float, float]:
    """Valores p de Kupiec (cobertura nominal de 80%) e Christoffersen (independência)."""
    yv, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    miss = ((yv < q[:, P10]) | (yv > q[:, P90])).astype(int)
    n0, n1 = np.bincount(miss, minlength=2)
    lr_uc = 2.0 * (_loglik(n0, n1) - _loglik(n0, n1, 0.2))

    states = _consecutive_pairs(y.index, miss, freq=freq, groups=groups)
    a, b, c, d = np.bincount(states, minlength=4)
    lr_ind = 2.0 * (_loglik(a, b) + _loglik(c, d) - _loglik(a + c, b + d))
    return float(chi2.sf(max(0.0, lr_uc), 1)), float(chi2.sf(max(0.0, lr_ind), 1))


# --------------------------------------------------------------------------- #
# Funções de custo para decisões assimétricas
# --------------------------------------------------------------------------- #
def reserve_cost(y, q) -> np.ndarray:
    """Política fixa de reserva na carga: margem P90−P50 a 10 €/MWh e défice a 300 €/MWh."""
    return 10.0 * (q[:, P90] - q[:, P50]) + 300.0 * np.maximum(np.asarray(y) - q[:, P90], 0.0)


def purchase_cost(y, amount, shortage: float, surplus: float = 10.0) -> np.ndarray:
    """Custo assimétrico por unidade (compra de energia ou planeamento de urgências)."""
    y, amount = np.asarray(y, dtype=float), np.asarray(amount, dtype=float)
    return shortage * np.maximum(y - amount, 0.0) + surplus * np.maximum(amount - y, 0.0)
