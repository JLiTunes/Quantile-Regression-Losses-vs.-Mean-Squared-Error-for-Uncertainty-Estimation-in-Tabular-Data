import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import QuantileRegressor

from data import CASES, features_carga, load_dataset, split
from metrics import TAUS
from models import calibrate, linear_qr


@pytest.mark.parametrize("case", CASES)
def test_split_keeps_timestamps_together(case):
    X, y = load_dataset(case)
    a, b = split(X.index, case)
    assert X.index.equals(y.index)
    assert X.index[a - 1] < X.index[a] < X.index[b] and X.index[b - 1] < X.index[b]
    assert not X.isna().any().any() and np.isfinite(y).all()
    if case == "Urgências":
        assert (a, b - a, len(X) - b) == (4800, 480, 840)
        assert set(X.index[a:b].year) == {2024}
        assert set(X.index[b:].year) == {2025, 2026}


def test_dual_solution_matches_primal():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(141, 3))
    y = X[:, 0] + rng.normal(size=len(X))
    levels = [0.1, 0.5, 0.9]
    beta = linear_qr(X, y, levels)
    for i, t in enumerate(levels):
        model = QuantileRegressor(quantile=t, alpha=0, solver="highs").fit(X, y)
        np.testing.assert_allclose(beta[0, i] + X @ beta[1:, i], model.predict(X), atol=1e-6)


def test_calibration_only_uses_past_errors():
    q = np.tile(TAUS, (8, 1))
    q[5:] += 10
    expected = np.tile(10 + np.quantile(np.arange(5), TAUS), (3, 1))
    np.testing.assert_allclose(calibrate(q, np.arange(5)), expected)


def test_energy_history_respects_gaps_and_holiday_eve():
    hours = pd.date_range("2024-12-01", "2024-12-26", freq="h", tz="Europe/Lisbon")
    frame = pd.DataFrame(dict(
        instante=hours, hora=hours.hour, dia_semana=hours.day_of_week,
        mes=hours.month, mw=np.arange(len(hours)), fracao_bt=0.5,
    ))
    result = features_carga(frame.drop(index=200))
    assert not result["instante"].between(hours[200], hours[368]).any()
    assert result.loc[result["instante"].dt.day == 24, "vespera_feriado"].eq(1).all()
    assert (result["mw"] - result["mw_lag24"]).eq(24).all()
