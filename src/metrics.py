import numpy as np

# file that defines metrics like pinball loss so we have a consistent meaning for all models

def pinball_loss(y, q, tau): 
    d = np.asarray(y) - np.asarray(q)
    return np.mean(np.maximum(tau * d, (tau - 1) * d))

def picp(y, lower, upper): #prediction interval coverage probability - answers whether the interval contains the truth as often as it promises:
    y = np.asarray(y)
    return np.mean((y >= lower) & (y <= upper))

def mean_width(lower, upper): #just mean interval width, not a loss function, but useful for comparing models
    return np.mean(upper - lower)

def crps_from_quantiles(y, preds, taus): #standard metric for evaluating a full predicted probability distribution
    return np.mean([pinball_loss(y, preds[:, i], t) for i, t in enumerate(taus)])

def calibration(y, preds): #fraction of y below each predicted quantile, one value per tau, ideally it is close to tau 
    y = np.asarray(y)
    below = y[:, None] <= preds 
    return np.mean(below, axis=0) 

def crossing_rate(preds): # fraction of rows where the predicted quantiles are out of order (quantile crossing), ideally it is 0
    diff = np.diff(preds, axis=1) 
    cross = np.any(diff < 0, axis=1) 
    return np.mean(cross) 

def rmse(y, y_hat): # root mean squared error - measures the error of a point prediction
    y = np.asarray(y)
    return np.sqrt(np.mean((y - y_hat)**2))

def mae(y, y_hat): # mean absolute error - average size of the point prediction error, it's less sensitive to large errors than rmse
    y = np.asarray(y)
    return np.mean(np.abs(y - y_hat)) 

def interval_metrics(y, preds): # PICP and mean width of the four nested central intervals (80%, 60%, 40%, 20%), PICP should match the nominal level 
    y = np.asarray(y)
    out = {}
    for i in range(4): 
        lower = preds[:, i]
        upper = preds[:, 8-i]
        nom = 80 - 20 * i

        out[f"picp_{nom}"] = picp(y, lower, upper)
        out[f"width_{nom}"] = mean_width(lower, upper)

    return out