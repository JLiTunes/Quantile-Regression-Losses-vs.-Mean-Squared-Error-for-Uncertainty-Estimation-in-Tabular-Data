import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

TAUS = np.round(np.arange(0.1, 1.0, 0.1), 1)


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
