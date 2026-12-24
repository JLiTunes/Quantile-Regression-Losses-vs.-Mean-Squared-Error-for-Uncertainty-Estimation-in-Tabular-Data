import numpy as np
import pandas as pd
import pytest

from metrics import (
    TAUS, bootstrap_ci, coverage_tests, crossing_rate,
    interval_scores, pinball, purchase_cost, reserve_cost,
)


def test_point_forecast_pinball_is_half_absolute_error():
    q = np.full((3, len(TAUS)), 5.0)
    np.testing.assert_allclose(2 * pinball([2, 5, 6], q), [3, 0, 1])


def test_nonconstant_quantiles_and_winkler_score():
    q = np.tile(np.arange(1, 20), (3, 1))
    y = np.array([1, 2, 18])
    result = interval_scores(y, q)
    assert result["cob"] == pytest.approx(2 / 3)
    assert result["largura"] == 16
    assert result["winkler"] == pytest.approx(16 + 10 / 3)
    expected = [
        sum((t if v >= j else 1 - t) * abs(v - j) for j, t in enumerate(TAUS, 1)) / 19
        for v in y
    ]
    np.testing.assert_allclose(pinball(y, q), expected)
    with pytest.raises(ValueError):
        pinball(y, q[:, ::-1])


def test_crossing_rate():
    q = np.tile(np.arange(19, dtype=float), (4, 1))
    q[1, 5] = q[1, 4] - 1.0
    assert crossing_rate(q) == pytest.approx(25.0)


def test_coverage_tests_nominal_and_grouped():
    idx = pd.date_range("2025-01-01", periods=100, freq="h")
    q = np.tile(np.arange(1, 20, dtype=float), (100, 1))
    # Exactly 20% misses, evenly spaced every 5th step
    y = pd.Series(np.where(np.arange(100) % 5 == 0, 0.0, 10.0), index=idx)
    p_uc, p_ind = coverage_tests(y, q, freq="h")
    assert p_uc == pytest.approx(1.0)
    assert 0.0 <= p_ind <= 1.0

    # Monthly panel grouped by entity
    months = pd.date_range("2025-01-01", periods=12, freq="MS").repeat(2)
    groups = np.tile([0, 1], 12)
    ym = pd.Series(np.where(np.arange(24) % 5 == 0, 0.0, 10.0), index=months)
    qm = np.tile(np.arange(1, 20, dtype=float), (24, 1))
    p_uc_m, p_ind_m = coverage_tests(ym, qm, freq="M", groups=groups)
    assert 0.0 <= p_uc_m <= 1.0 and 0.0 <= p_ind_m <= 1.0


def test_costs_and_daily_bootstrap():
    q = np.tile(np.arange(1, 20), (2, 1))
    y = np.array([8, 20])
    np.testing.assert_equal(reserve_cost(y, q), [80, 680])
    np.testing.assert_equal(purchase_cost(y, 10, 300), [20, 3000])

    dates = pd.date_range("2024-01-01", periods=5).repeat(2)
    np.testing.assert_equal(bootstrap_ci([0, 2] * 5, dates), [1, 1])
