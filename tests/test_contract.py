import numpy as np

from main import MODELS, fit_and_predict, TAUS
from data import load_synthetic, split

def test_all_models():
    X, y, _ = load_synthetic(n=200)
    train, val, test = split(X, y) 

    for key, model in MODELS.items():
        preds = fit_and_predict(model, train, val, test)
        assert preds.shape == (len(test[0]), len(TAUS)), f"{key}: invalid shape {preds.shape}"
        assert np.isfinite(preds).all(), f"{key}: contains NaN or inf"

        preds2 = fit_and_predict(model, train, val, test)
        assert np.allclose(preds, preds2), f"{key}: non deterministic"