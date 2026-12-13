import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import norm

PARAMS = dict(n_estimators=200, learning_rate=0.05, verbose=-1)


def fit_lgbm_gaussian(X_train, y_train, X_val, y_val, X_test, taus):
    """Squared error; intervalos gaussianos com sigma estimado na validação."""
    model = LGBMRegressor(**PARAMS).fit(X_train, y_train)
    sigma = np.sqrt(np.mean((y_val - model.predict(X_val)) ** 2))
    return model.predict(X_test)[:, None] + sigma * norm.ppf(taus)


def fit_lgbm_quantile(X_train, y_train, X_test, taus):
    """Um modelo com pinball loss por cada tau."""
    return np.column_stack([
        LGBMRegressor(objective="quantile", alpha=tau, **PARAMS).fit(X_train, y_train).predict(X_test)
        for tau in taus
    ])


def fit_lgbm_hetero(X_train, y_train, X_val, y_val, X_test, taus):
    """Como o gaussiano, mas um segundo modelo prevê a variância em função de x."""
    mean = LGBMRegressor(**PARAMS).fit(X_train, y_train)
    # resíduos de validação: os de treino subestimariam a variância
    var = LGBMRegressor(**PARAMS).fit(X_val, (y_val - mean.predict(X_val)) ** 2)
    sigma = np.sqrt(np.clip(var.predict(X_test), 1e-6, None))
    return mean.predict(X_test)[:, None] + sigma[:, None] * norm.ppf(taus)

# --------------------------------------------------------------------------- #
# Modelos usados nos dois casos de estudo: LightGBM afinado e CatBoost
# --------------------------------------------------------------------------- #
# As funcoes de cima sao as originais e ficam como estao. Esta versao usa os
# hiperparametros escolhidos para a carga horaria e para as rendas, prepara as
# colunas de texto e acrescenta o CatBoost (MultiQuantile e por quantil).

import pandas as pd

from metrics import garantir_ordem

try:
    from catboost import CatBoostRegressor, Pool
except ImportError:  # pragma: no cover
    CatBoostRegressor = None

PARAMS_PT = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=0,
    verbose=-1,
)


def _categoricas(X: pd.DataFrame) -> list[str]:
    """Colunas que nao sao numericas: texto ou categoria."""
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


def _preparar(X_treino: pd.DataFrame, X_teste: pd.DataFrame):
    """Colunas de texto passam a categoria, como o LightGBM espera."""
    A, B = X_treino.copy(), X_teste.copy()
    categoricas = _categoricas(A)
    for coluna in categoricas:
        A[coluna] = A[coluna].astype("category")
        B[coluna] = B[coluna].astype("category")
    return A, B, categoricas


def fit_lgbm_quantile_pt(X_train, y_train, X_test, taus):
    """Um modelo por quantil, com objective='quantile'."""
    A, B, categoricas = _preparar(X_train, X_test)
    colunas = []
    for tau in taus:
        modelo = LGBMRegressor(objective="quantile", alpha=float(tau), **PARAMS_PT)
        modelo.fit(A, y_train, categorical_feature=categoricas or "auto")
        colunas.append(modelo.predict(B))
    return garantir_ordem(np.column_stack(colunas))


def fit_lgbm_hetero_pt(X_train, y_train, X_test, taus):
    """MSE com arvores: media L2 e uma segunda LightGBM para sigma(x).

    Existe para comparar a perda MSE com a perda quantilica no mesmo tipo de
    modelo. A banda e gaussiana, por isso simetrica em torno da media.
    """
    A, B, categoricas = _preparar(X_train, X_test)
    media = LGBMRegressor(**PARAMS_PT)
    media.fit(A, y_train, categorical_feature=categoricas or "auto")
    residuos2 = (np.asarray(y_train, dtype=float) - media.predict(A)) ** 2

    variancia = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=0,
        verbose=-1,
    )
    variancia.fit(A, residuos2, categorical_feature=categoricas or "auto")

    sigma = np.sqrt(np.clip(variancia.predict(B), 1e-6, None))
    return media.predict(B)[:, None] + sigma[:, None] * norm.ppf(taus)[None, :]


# --------------------------------------------------------------------------- #
# CatBoost
# --------------------------------------------------------------------------- #
def _preparar_catboost(X_treino: pd.DataFrame, X_teste: pd.DataFrame):
    """CatBoost aceita categoricas como texto: converte e alinha as colunas."""
    A, B = X_treino.copy(), X_teste.copy()
    for coluna in _categoricas(A):
        A[coluna] = A[coluna].astype(str)
        B[coluna] = B[coluna].astype(str)
    return A, B


def _catboost(loss: str, iterations: int, A, B, y):
    """Treina um CatBoost com a loss pedida e devolve as previsoes, 2D."""
    if CatBoostRegressor is None:
        raise ImportError("catboost nao instalado")

    cat = _categoricas(A)   # a freguesia entra como texto, nao como numero
    modelo = CatBoostRegressor(
        loss_function=loss,
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        random_seed=0,
        task_type="CPU",
        verbose=False,
        allow_writing_files=False,
    )
    modelo.fit(Pool(A, y, cat_features=cat))
    Q = np.asarray(modelo.predict(Pool(B, cat_features=cat)), dtype=float)
    return Q if Q.ndim == 2 else Q.reshape(len(B), -1)


def fit_catboost_multiquantile(X_train, y_train, X_test, taus):
    """Um so modelo para todos os quantis (so CPU). A ordem e imposta no fim."""
    A, B = _preparar_catboost(X_train, X_test)
    alfas = ",".join(f"{t:.2f}" for t in taus)
    return garantir_ordem(_catboost(f"MultiQuantile:alpha={alfas}", 600, A, B, y_train))


def fit_catboost_quantile(X_train, y_train, X_test, taus):
    """Um modelo por quantil. Serve para comparar com o MultiQuantile."""
    A, B = _preparar_catboost(X_train, X_test)
    colunas = [_catboost(f"Quantile:alpha={float(t):.2f}", 400, A, B, y_train) for t in taus]
    return garantir_ordem(np.hstack(colunas))
