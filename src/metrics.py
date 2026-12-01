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