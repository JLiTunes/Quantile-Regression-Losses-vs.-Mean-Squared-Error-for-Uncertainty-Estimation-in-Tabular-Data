import statsmodels.api as sm

def run_quantile_regression(X, y, tau=0.5):
    X = sm.add_constant(X)

    model = sm.QuantReg(y, X)
    result = model.fit(q=tau)

    print(result.summary())
    return result