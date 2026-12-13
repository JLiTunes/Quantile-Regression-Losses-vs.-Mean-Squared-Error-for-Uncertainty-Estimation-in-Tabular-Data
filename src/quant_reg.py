import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

TAUS = np.round(np.arange(0.05, 0.96, 0.05), 2)   # 5% a 95%, 19 quantis (os dois casos de estudo)


def fit_linear_qr_all(X_train, y_train, X_test, taus=TAUS):
    features = StandardScaler().fit(X_train)
    target = StandardScaler().fit(np.asarray(y_train).reshape(-1, 1))
    y_scaled = target.transform(np.asarray(y_train).reshape(-1, 1)).ravel()
    X_train = sm.add_constant(features.transform(X_train), has_constant="add")
    X_test = sm.add_constant(features.transform(X_test), has_constant="add")
    preds = np.zeros((len(X_test), len(taus)))
    for i, tau in enumerate(taus):
        preds[:, i] = sm.QuantReg(y_scaled, X_train).fit(q=tau, max_iter=2000).predict(X_test)
    return preds * target.scale_[0] + target.mean_[0]


# --------------------------------------------------------------------------- #
# Versao usada nos dois casos de estudo: solver HiGHS e limite de linhas
# --------------------------------------------------------------------------- #
# O solver exato do statsmodels cresce depressa com o numero de linhas. Os dois casos
# de estudo tem dezenas de milhares de horas, por isso o ajuste usa o HiGHS do
# scikit-learn com um limite de linhas (as mais recentes do treino). Os quantis sao
# os 19 de TAUS, de 5% a 95%.

from sklearn.linear_model import QuantileRegressor

from metrics import garantir_ordem


def fit_linear_qr_highs(X_train, y_train, X_test, taus=TAUS, max_linhas: int = 6000):
    """Um ajuste por tau, com dummies e o solver HiGHS.

    O solver exato cresce depressa com o numero de linhas. Para manter o tempo de
    execucao razoavel fica um limite de linhas (as mais recentes), suficiente para
    estimar coeficientes estaveis.
    """
    import pandas as pd

    if len(X_train) > max_linhas:
        X_train = X_train.iloc[-max_linhas:]
        y_train = np.asarray(y_train)[-max_linhas:]

    A = pd.get_dummies(X_train, drop_first=True, dtype=float)
    B = pd.get_dummies(X_test, drop_first=True, dtype=float).reindex(columns=A.columns, fill_value=0.0)
    y = np.asarray(y_train, dtype=float)

    colunas = [
        np.asarray(QuantileRegressor(quantile=float(tau), alpha=0.0, solver="highs").fit(A, y).predict(B), dtype=float)
        for tau in taus
    ]
    return garantir_ordem(np.column_stack(colunas))
