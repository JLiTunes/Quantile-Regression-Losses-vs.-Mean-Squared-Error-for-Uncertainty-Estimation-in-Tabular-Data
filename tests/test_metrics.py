import numpy as np
import pandas as pd
import pytest

from metrics import TAUS, bootstrap, crps, purchase, reserve, scores


def test_point_forecast_crps_is_absolute_error():
    q = np.full((3, len(TAUS)), 5.)
    np.testing.assert_allclose(crps([2, 5, 6], q), [3, 0, 1])


def test_nonconstant_quantiles_and_interval():
    q = np.tile(np.arange(1, 20), (3, 1))
    y = np.array([1, 2, 18])
    # P10 = 2, P90 = 18. Um valor falha por uma unidade.
    result = scores(y, q)
    assert result["PICP (%)"] == pytest.approx(200/3)
    assert result["MPIW"] == 16
    assert result["IS"] == pytest.approx(16 + 10/3)
    expected = [2 * sum((t if v >= j else 1-t) * abs(v-j)
                        for j, t in enumerate(TAUS, 1)) / 19 for v in y]
    np.testing.assert_allclose(crps(y, q), expected)
    with pytest.raises(ValueError):
        crps(y, q[:, ::-1])


def test_costs_use_different_decisions():
    q = np.tile(np.arange(1, 20), (2, 1))
    y = np.array([8, 20])
    np.testing.assert_equal(reserve(y, q), [80, 680])
    np.testing.assert_equal(purchase(y, 10, 300), [20, 3000])


def test_daily_bootstrap_keeps_sensors_paired():
    dates = pd.date_range("2024-01-01", periods=5).repeat(2)
    np.testing.assert_equal(bootstrap([0, 2] * 5, dates), [1, 1])
