import numpy as np

from data import load_synthetic_noise
from metrics import calibration
from benchmark import TAUS


def test_noise_quantiles_calibrated():
    for noise in ["gaussian", "skewed", "heavy"]:
        X, y, true_q = load_synthetic_noise(n=100000, noise=noise)
        Q = np.column_stack([true_q(X, tau) for tau in TAUS])
        calib = calibration(y, Q)
        assert np.allclose(calib, TAUS, atol=0.01), (noise, calib)
