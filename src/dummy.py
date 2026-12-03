import numpy as np

def fit_dummy(X_train, y_train, X_test, taus): # reference baseline, ignores X, any other model should beat it 
    quantiles = np.quantile(y_train, taus)
    return np.tile(quantiles, (len(X_test), 1)) 