import numpy as np
import statsmodels.api as sm

TAUS = np.round(np.arange(0.1, 1.0, 0.1), 1)


def fit_linear_qr_all(X_train, y_train, X_test, taus=TAUS):
    X_train = sm.add_constant(X_train, has_constant="add")
    X_test = sm.add_constant(X_test, has_constant="add")
    preds = np.zeros((len(X_test), len(taus)))
    for i, tau in enumerate(taus):
        preds[:, i] = sm.QuantReg(y_train, X_train).fit(q=tau).predict(X_test)
    return preds  # (n_test, 9), one column per tau