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
