import numpy as np
from metrics import pinball, picp, quantile_crossing_rate

def test_pinball():
    y = np.array([0, 1, 2, 3, 4])
    q = np.full(5, 2)
    assert np.isclose(pinball(y, q[:, None], [0.9])[0], 0.6)

def test_picp_infinite_interval():
    y = np.array([0, 1, 2, 3, 4])
    lower = np.full(5, -np.inf)
    upper = np.full(5, np.inf)
    assert np.isclose(picp(y, lower, upper), 1)

def test_picp_zero_width():
    y = np.array([0, 1, 2, 3, 4])
    lower = upper = np.full(5, 10)
    assert np.isclose(picp(y, lower, upper), 0)

def test_crossing_sorted():
    preds = np.tile(np.arange(9), (4, 1))
    assert np.isclose(quantile_crossing_rate(preds), 0)

def test_crossing_one_row():
    Q = np.tile(np.arange(9), (4, 1)).astype(float)
    Q[0, 3], Q[0, 4] = 4, 3
    assert np.isclose(quantile_crossing_rate(Q), (1/4))
