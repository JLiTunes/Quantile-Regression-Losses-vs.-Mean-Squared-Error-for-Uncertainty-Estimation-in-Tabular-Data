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