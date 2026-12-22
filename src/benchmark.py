"""Experiências emparelhadas sobre o mesmo treino, calibração e teste."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import linprog
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from data import dataset
from metrics import TAUS

CASES = ("Carga", "Rendas", "Ruído")
GLOBAL, LINEAR, QR = "Linear σ global", "Linear σ(x)", "Linear QR"
LGB, LQR = "LightGBM σ(x)", "LightGBM QR"
CAT, MULTI = "CatBoost QR", "CatBoost MultiQuantile"

# resíduos usados para estimar a escala do MSE: "oof" mede-os em blocos de tempo que o modelo da média não viu, "treino" repete o ajuste no próprio treino
RESIDUALS = "oof"
FOLDS = 5


@dataclass
class Result:
    sizes: tuple
    y: pd.Series
    raw: dict
    calibrated: dict
    coefficients: pd.DataFrame


def split(index, case):
    """Mantém cada instante inteiro, incluindo todos os sensores simultâneos."""
    if not index.is_monotonic_increasing or index.hasnans:
        raise ValueError("É necessário um índice temporal ordenado e válido.")
    if case == "Rendas":
        return index.year.searchsorted([2024, 2025])
    test = index.searchsorted(index[int(0.75 * len(index))])
    cal = index.searchsorted(index[int(0.85 * test)])
    return cal, test


def linear_qr(X, y, taus=TAUS):
    """Resolve o dual da regressão quantílica com HiGHS, sem limitar o treino.

    min -y'u, X'u = 0, tau-1 <= u <= tau. Os multiplicadores das igualdades
    dão os coeficientes com sinal invertido. A primeira coluna é a constante.
    """
    design = np.column_stack([np.ones(len(X)), X])
    coefficients = []
    for tau in taus:
        fit = linprog(-y, A_eq=design.T, b_eq=np.zeros(design.shape[1]),
                      bounds=(tau - 1, tau), method="highs-ipm")
        if not fit.success:
            raise RuntimeError(f"HiGHS, tau={tau}: {fit.message}")
        coefficients.append(-fit.eqlin.marginals)
    return np.column_stack(coefficients)


def squared_residuals(fit_predict, X, y, index):
    """Resíduos quadráticos da média, fora da amostra quando RESIDUALS == "oof".
    O treino é dividido em blocos consecutivos de instantes inteiros. Para cada
    bloco, a média é ajustada nos restantes e avaliada nesse bloco. Assim a
    escala aprende o tamanho dos erros que o modelo comete em dados novos. """
    
    if RESIDUALS == "treino":
        return (y - fit_predict(X, y, X)) ** 2
    instants = pd.Index(index).unique()
    blocks = np.array_split(np.arange(len(instants)), min(FOLDS, len(instants)))
    position = instants.get_indexer(index)
    out = np.empty(len(y))
    for block in blocks:
        held = np.isin(position, block)
        out[held] = fit_predict(X[~held], y[~held], X[held])
    return (y - out) ** 2


def forecasts(X, y, Z):
    """Produz as previsões de calibração e teste num único ajuste por modelo."""
    pred = {"Empírico": np.tile(np.quantile(y, TAUS), (len(Z), 1))}
    A, B = X.copy(), Z.copy()
    if "geocod" in A:
        A["geocod"] = A.geocod.astype("category")
        B["geocod"] = B.geocod.astype(A.geocod.dtype)
    x, z = [pd.get_dummies(df, drop_first=True, dtype=float) for df in (A, B)]
    mean = LinearRegression().fit(x, y)
    residuals = squared_residuals(
        lambda a, b, c: LinearRegression().fit(a, b).predict(c), x, y, X.index)
    mu = mean.predict(z)[:, None]
    normal = norm.ppf(TAUS)
    pred[GLOBAL] = mu + np.sqrt(residuals.mean()) * normal
    variance = HistGradientBoostingRegressor(random_state=0).fit(x, residuals)
    pred[LINEAR] = mu + np.sqrt(variance.predict(z).clip(1e-6))[:, None] * normal
    beta = linear_qr(x, y)
    pred[QR] = beta[0] + z.to_numpy() @ beta[1:]
    coef = pd.DataFrame(beta[1:], index=x.columns, columns=TAUS)
    coef["MSE"] = mean.coef_

    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=30,
                  colsample_bytree=0.9, random_state=0, verbosity=-1, n_jobs=4)
    mean = LGBMRegressor(**params).fit(A, y)
    residuals = squared_residuals(
        lambda a, b, c: LGBMRegressor(**params).fit(a, b).predict(c), A, y, X.index)
    variance = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             random_state=0, verbosity=-1, n_jobs=4).fit(A, residuals)
    pred[LGB] = mean.predict(B)[:, None] + np.sqrt(variance.predict(B).clip(1e-6))[:, None] * normal
    pred[LQR] = np.column_stack([
        LGBMRegressor(**params, objective="quantile", alpha=t).fit(A, y).predict(B)
        for t in TAUS
    ])

    def catboost(loss, rounds):
        model = CatBoostRegressor(loss_function=loss, iterations=rounds, depth=6,
                                  learning_rate=0.05, random_seed=0, thread_count=4,
                                  verbose=False, allow_writing_files=False)
        return model.fit(X, y, cat_features=["geocod"] if "geocod" in X else []).predict(Z)

    pred[MULTI] = catboost("MultiQuantile:alpha=" + ",".join(map(str, TAUS)), 600)
    pred[CAT] = np.column_stack([catboost(f"Quantile:alpha={t}", 400) for t in TAUS])
    return pred, coef


def calibrate(q, observed):
    """Estima os 19 deslocamentos exclusivamente no bloco anterior ao teste."""
    n = len(observed)
    errors = np.asarray(observed)[:, None] - q[:n]
    delta = [np.quantile(errors[:, j], t) for j, t in enumerate(TAUS)]
    return np.maximum.accumulate(q[n:] + delta, axis=1)


@threadpool_limits.wrap(limits=1, user_api="blas")
@threadpool_limits.wrap(limits=4, user_api="openmp")
def run_case(case):
    X, y = dataset(case)
    a, b = split(X.index, case)
    predictions, coef = forecasts(X.iloc[:a], y.iloc[:a].to_numpy(), X.iloc[a:])
    raw, calibrated = {}, {}
    for model, q in predictions.items():
        if q.shape != (len(X) - a, len(TAUS)) or not np.isfinite(q).all():
            raise ValueError(f"Previsões inválidas para {case}, {model}")
        q = np.maximum.accumulate(q, axis=1)
        raw[model] = q[b-a:]
        calibrated[model] = calibrate(q, y.iloc[a:b])
    return Result((a, b-a, len(X)-b), y.iloc[b:], raw, calibrated, coef)
