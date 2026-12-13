import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

def fit_gaussian_global(X_train, y_train, X_val, y_val, X_test, taus):
    m = LinearRegression()
    m.fit(X_train, y_train )

    residuals = y_val - m.predict(X_val)    
    sigma = np.sqrt(np.mean(residuals ** 2))

    mu = m.predict(X_test)

    return mu[:, None] + sigma * norm.ppf(taus)[None, :]    #The z-scores for the quantiles are multiplied by the standard deviation and added to the mean prediction to get the quantile predictions.

def fit_gaussian_hetero(X_tr, y_tr, X_val, y_val, X_te, taus): #sigma is now one value per row, so we can have heteroscedasticity (different variance for different rows)
    m = LinearRegression().fit(X_tr, y_tr)
    mu_te = m.predict(X_te)

    res2_tr = (y_tr - m.predict(X_tr)) ** 2
    v = LinearRegression().fit(X_tr, res2_tr)

    #sigma(x) = sqrt of predicted variance (clipped so it stays positive)
    sigma_te = np.sqrt(np.clip(v.predict(X_te), 1e-6, None))

    return mu_te[:, None] + sigma_te[:, None] * norm.ppf(taus)[None, :]
# --------------------------------------------------------------------------- #
# Versao usada nos dois casos de estudo: sigma dos residuos de treino
# --------------------------------------------------------------------------- #
# As funcoes de cima estimam o sigma na validacao. Nos dois casos de estudo a
# validacao e a calibracao (15% das horas) e o teste fica no fim do tempo, por isso
# o sigma sai dos residuos de treino e a variancia e prevista por gradient boosting.
# E esta a versao que produz os numeros do relatorio.

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def _dummies(X_treino: pd.DataFrame, X_teste: pd.DataFrame):
    """One-hot das colunas de texto, com as mesmas colunas nos dois lados."""
    A = pd.get_dummies(X_treino, drop_first=True, dtype=float)
    B = pd.get_dummies(X_teste, drop_first=True, dtype=float)
    return A, B.reindex(columns=A.columns, fill_value=0.0)


def fit_gaussian_global_pt(X_train, y_train, X_test, taus):
    """MSE classico: media linear e um sigma unico para todos os casos."""
    A, B = _dummies(X_train, X_test)
    modelo = LinearRegression().fit(A, y_train)
    residuos = np.asarray(y_train, dtype=float) - modelo.predict(A)
    sigma = float(np.sqrt(np.mean(residuos**2)))
    return modelo.predict(B)[:, None] + sigma * norm.ppf(taus)[None, :]


def fit_gaussian_hetero_pt(X_train, y_train, X_test, taus):
    """MSE com sigma(x): um segundo modelo preve o quadrado do residuo.

    Mantem a previsao central do MSE, mas a banda ja se adapta ao caso.
    """
    A, B = _dummies(X_train, X_test)
    media = LinearRegression().fit(A, y_train)
    residuos2 = (np.asarray(y_train, dtype=float) - media.predict(A)) ** 2

    variancia = HistGradientBoostingRegressor(random_state=0).fit(A, residuos2)
    sigma = np.sqrt(np.clip(variancia.predict(B), 1e-6, None))
    return media.predict(B)[:, None] + sigma[:, None] * norm.ppf(taus)[None, :]
