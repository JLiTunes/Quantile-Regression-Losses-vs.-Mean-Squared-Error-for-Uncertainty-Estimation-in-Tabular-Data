"""Implementação unificada dos 12 modelos e da calibração por quantil.

Todos os modelos são avaliados sobre o mesmo par (treino, avaliação) e com
`n_jobs=1` por omissão para que os tempos reflitam um único núcleo de CPU.
"""
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from quantile_forest import RandomForestQuantileRegressor
from scipy.optimize import linprog
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from metrics import TAUS

# Nomes canónicos usados nas tabelas, gráficos e cache.
EMP = "Empírico"
GLOBAL, LINEAR, QR = "MSE linear σ const.", "MSE linear σ(x)", "QR linear"
RF, QRF = "RF + σ(x)", "QRF"
LGB, LQR = "LightGBM MSE σ(x)", "LightGBM quantílico"
LGB_MAE = "LightGBM MAE σ(x)"  # variante robusta, só para a Tabela 11 (fora de MODEL_ORDER)
CAT, MULTI = "CatBoost quantílico", "CatBoost MultiQuantile"
MLP, MLPQ = "MLP MSE + σ(x)", "MLP multi-quantil"

MODEL_ORDER = (EMP, GLOBAL, LINEAR, QR, RF, QRF, LGB, LQR, CAT, MULTI, MLP, MLPQ)
SEEDS = (0, 1, 2)
OOF_FRACTIONS = (0.4, 0.55, 0.7, 0.85)


# --------------------------------------------------------------------------- #
# Utilitários partilhados entre famílias
# --------------------------------------------------------------------------- #
def prepare_features(X_train: pd.DataFrame, X_eval: pd.DataFrame):
    """Devolve versões categórica (boosting) e one-hot (lineares, florestas e MLP)."""
    A, B = X_train.copy(), X_eval.copy()
    if "uls" in A:
        A["uls"] = A["uls"].astype("category")
        B["uls"] = pd.Categorical(B["uls"], categories=A["uls"].cat.categories)
    x_num = pd.get_dummies(A, drop_first=True, dtype=float)
    z_num = pd.get_dummies(B, drop_first=True, dtype=float).reindex(columns=x_num.columns, fill_value=0.0)
    return A, B, x_num, z_num


def _gaussian_band(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Constrói os 19 quantis gaussianos μ(x) + z_τ · σ(x) a partir da média e variância."""
    sigma = np.sqrt(np.clip(variance, 1e-6, None))[:, None]
    return np.asarray(mean)[:, None] + sigma * norm.ppf(TAUS)


def oof_squared_residuals(fit_predict, X, y, index: pd.DatetimeIndex) -> np.ndarray:
    """Resíduos quadráticos fora da amostra em quatro blocos temporais sucessivos.

    Cada bloco é previsto apenas com o passado; o primeiro bloco (40% iniciais)
    fica sem resíduo (`NaN`) e é excluído do ajuste do modelo de variância.
    """
    times = index.unique()
    edges = [times[int(len(times) * f)] for f in OOF_FRACTIONS]
    residuals = np.full(len(y), np.nan)
    for start, end in zip(edges, edges[1:] + [None]):
        past = np.asarray(index < start)
        block = ~past if end is None else (~past & np.asarray(index < end))
        residuals[block] = (y[block] - fit_predict(X[past], y[past], X[block])) ** 2
    return residuals


def calibrate(q: np.ndarray, y_cal) -> np.ndarray:
    """Calibração tipo CQR: soma o quantil τ dos erros de calibração e reordena."""
    y_cal = np.asarray(y_cal, dtype=float)
    n = len(y_cal)
    errors = y_cal[:, None] - q[:n]
    delta = np.array([np.quantile(errors[:, j], t) for j, t in enumerate(TAUS)])
    return np.sort(q[n:] + delta, axis=1)


# --------------------------------------------------------------------------- #
# Modelos implementados diretamente (LP dual e MLP multi-saída)
# --------------------------------------------------------------------------- #
def linear_qr(X, y, taus=TAUS) -> np.ndarray:
    """Resolve o dual da regressão quantílica linear via HiGHS (1.ª coluna = interceção).

    Problema dual: min −yᵀu sujeito a Xᵀu = 0 e τ−1 ≤ u ≤ τ.
    Os multiplicadores das igualdades devolvem os coeficientes com sinal invertido.
    """
    design = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    y = np.asarray(y, dtype=float)
    coefs = []
    for tau in taus:
        fit = linprog(-y, A_eq=design.T, b_eq=np.zeros(design.shape[1]),
                      bounds=(tau - 1.0, tau), method="highs-ipm")
        if not fit.success:
            raise RuntimeError(f"HiGHS falhou para tau={tau}: {fit.message}")
        coefs.append(-fit.eqlin.marginals)
    return np.column_stack(coefs)


def mlp_fit_predict(x: np.ndarray, y: np.ndarray, z: np.ndarray, taus=None,
                    seed: int = 0, epochs: int = 40, batch_size: int = 256, lr: float = 1e-3) -> np.ndarray:
    """MLP com 2 camadas ocultas de 64 unidades ReLU e Adam (MSE ou multi-quantil)."""
    rng = np.random.default_rng(seed)
    mx, sx = x.mean(0), x.std(0) + 1e-8
    my, sy = y.mean(), y.std() + 1e-8
    xn, zn, yn = (x - mx) / sx, (z - mx) / sx, ((y - my) / sy)[:, None]

    # Inicialização de He para ReLU; bias a zeros.
    dims = [xn.shape[1], 64, 64, 1 if taus is None else len(taus)]
    params = [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(dims, dims[1:])]
    params += [np.zeros(b) for b in dims[1:]]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    step = 0
    for _ in range(epochs):
        perm = rng.permutation(len(xn))
        for i in range(0, len(xn), batch_size):
            j = perm[i:i + batch_size]
            h1 = np.maximum(xn[j] @ params[0] + params[3], 0.0)
            h2 = np.maximum(h1 @ params[1] + params[4], 0.0)
            out = h2 @ params[2] + params[5]
            # Derivada da MSE ou da perda pinball média em relação à saída.
            d3 = (2.0 * (out - yn[j]) / len(j) if taus is None
                  else ((yn[j] < out) - taus) / (len(j) * len(taus)))
            d2 = (d3 @ params[2].T) * (h2 > 0.0)
            d1 = (d2 @ params[1].T) * (h1 > 0.0)
            grads = [xn[j].T @ d1, h1.T @ d2, h2.T @ d3, d1.sum(0), d2.sum(0), d3.sum(0)]
            step += 1
            bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
            for k in range(6):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                params[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

    pred = np.maximum(np.maximum(zn @ params[0] + params[3], 0.0) @ params[1] + params[4], 0.0) @ params[2] + params[5]
    return pred * sy + my


# --------------------------------------------------------------------------- #
# Treino e previsão de todos os modelos
# --------------------------------------------------------------------------- #
def fit_all_models(X_train: pd.DataFrame, y_train: np.ndarray, X_eval: pd.DataFrame, n_jobs: int = 1):
    """Ajusta os 12 modelos sobre `(X_train, y_train)` e devolve `(previsões, tempos_s)`."""
    A, B, x_df, z_df = prepare_features(X_train, X_eval)
    x_np, z_np = x_df.to_numpy(float), z_df.to_numpy(float)
    cat_cols = [c for c in ("uls",) if c in X_train]
    preds, timings = {}, {}
    t0 = perf_counter()

    def mark(name: str, divisor: float = 1.0):
        nonlocal t0
        timings[name] = (perf_counter() - t0) / divisor
        t0 = perf_counter()

    # Linha de base: quantis empíricos incondicionais do treino.
    preds[EMP] = np.tile(np.quantile(y_train, TAUS), (len(X_eval), 1))
    mark(EMP)

    with threadpool_limits(limits=1, user_api="blas"):
        # --- Família linear (σ(x) usa HistGradientBoosting nos resíduos de treino) ---
        lin = LinearRegression().fit(x_np, y_train)
        lin_res2 = (y_train - lin.predict(x_np)) ** 2
        mu_lin = lin.predict(z_np)
        preds[GLOBAL] = _gaussian_band(mu_lin, np.full(len(z_np), lin_res2.mean()))
        mark(GLOBAL)

        var_lin = HistGradientBoostingRegressor(random_state=0).fit(x_np, lin_res2).predict(z_np)
        preds[LINEAR] = _gaussian_band(mu_lin, var_lin)
        mark(LINEAR)

        beta = linear_qr(x_np, y_train)
        preds[QR] = beta[0] + z_np @ beta[1:]
        mark(QR)

        # --- Família floresta (σ(x) usa resíduos out-of-bag) ---
        rf_params = dict(n_estimators=100, min_samples_leaf=10, random_state=0, n_jobs=n_jobs)
        rf = RandomForestRegressor(**rf_params, oob_score=True).fit(x_np, y_train)
        rf_res2 = (y_train - rf.oob_prediction_) ** 2
        var_rf = RandomForestRegressor(**rf_params).fit(x_np, rf_res2).predict(z_np)
        preds[RF] = _gaussian_band(rf.predict(z_np), var_rf)
        mark(RF)

        qrf = RandomForestQuantileRegressor(**rf_params, max_samples_leaf=None).fit(x_np, y_train)
        preds[QRF] = qrf.predict(z_np, quantiles=TAUS.tolist())
        mark(QRF)

        # --- Família LightGBM (σ(x) usa resíduos OOF temporais) ---
        lgb_params = dict(
            n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=30,
            colsample_bytree=0.9, random_state=0, verbosity=-1, n_jobs=n_jobs,
        )
        lgb_mean = LGBMRegressor(**lgb_params).fit(A, y_train)
        lgb_res2 = oof_squared_residuals(
            lambda tr_x, tr_y, va_x: LGBMRegressor(**lgb_params).fit(tr_x, tr_y).predict(va_x),
            A, y_train, A.index,
        )
        ok = np.isfinite(lgb_res2)
        lgb_var = LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            random_state=0, verbosity=-1, n_jobs=n_jobs,
        ).fit(A[ok], lgb_res2[ok])
        preds[LGB] = _gaussian_band(lgb_mean.predict(B), lgb_var.predict(B))
        mark(LGB)

        # Variante robusta: σ(x) ajustado a √(π/2)·|y − μ| com perda absoluta (L1).
        lgb_sigma = LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31, objective="l1",
            random_state=0, verbosity=-1, n_jobs=n_jobs,
        ).fit(A[ok], np.sqrt(np.pi / 2 * lgb_res2[ok]))
        preds[LGB_MAE] = _gaussian_band(lgb_mean.predict(B), lgb_sigma.predict(B) ** 2)
        mark(LGB_MAE)

        preds[LQR] = np.column_stack([
            LGBMRegressor(**lgb_params, objective="quantile", alpha=float(t)).fit(A, y_train).predict(B)
            for t in TAUS
        ])
        mark(LQR)

        # --- Família CatBoost (quantil individual e MultiQuantile) ---
        def fit_cat(loss: str, rounds: int):
            cb = CatBoostRegressor(
                loss_function=loss, iterations=rounds, depth=6, learning_rate=0.05,
                random_seed=0, thread_count=n_jobs, verbose=False, allow_writing_files=False,
            )
            return cb.fit(X_train, y_train, cat_features=cat_cols).predict(X_eval)

        preds[CAT] = np.column_stack([fit_cat(f"Quantile:alpha={float(t)}", 400) for t in TAUS])
        mark(CAT)

        preds[MULTI] = fit_cat("MultiQuantile:alpha=" + ",".join(str(float(t)) for t in TAUS), 600)
        mark(MULTI)

        # --- Família MLP (média de 3 seeds; tempo registado por seed) ---
        for s in SEEDS:
            res2 = oof_squared_residuals(
                lambda tr_x, tr_y, va_x, seed=s: mlp_fit_predict(tr_x, tr_y, va_x, seed=seed)[:, 0],
                x_np, y_train, X_train.index,
            )
            ok = np.isfinite(res2)
            mu = mlp_fit_predict(x_np, y_train, z_np, seed=s)[:, 0]
            var = mlp_fit_predict(x_np[ok], res2[ok], z_np, seed=s)[:, 0]
            preds[f"{MLP}#{s}"] = _gaussian_band(mu, var)
        mark(MLP, divisor=len(SEEDS))

        for s in SEEDS:
            preds[f"{MLPQ}#{s}"] = mlp_fit_predict(x_np, y_train, z_np, taus=TAUS, seed=s)
        mark(MLPQ, divisor=len(SEEDS))

    return preds, timings
