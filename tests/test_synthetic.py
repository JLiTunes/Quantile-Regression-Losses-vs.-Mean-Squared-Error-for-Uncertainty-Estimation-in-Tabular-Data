import numpy as np

from data import load_synthetic
from metrics import calibration
from quant_reg import TAUS

def test_quantiles_calibrated():
    X, y, true_q = load_synthetic(n=100000)
    x = X["x"].values 
    Q = np.column_stack([true_q(x, tau) for tau in TAUS]) 
    calib = calibration(y,Q)
    assert np.allclose(calib, TAUS, atol=0.01)