import numpy as np
import pandas as pd

from benchmark import FAMILIES, TAUS, folds, forecasts, score
from data import load_synthetic_noise


def test_temporal_folds_keep_whole_days():
    dates = pd.date_range("2024-01-01", periods=100, freq="12h").repeat(3)
    X = pd.DataFrame(index=dates)
    tests = set()
    for train, cal, test in folds(X, "Ruído"):
        days = dates.normalize()
        assert days[train].max() < days[cal].min() <= days[cal].max() < days[test].min()
        assert not tests.intersection(days[test])
        tests.update(days[test])
        assert len(test) == 30


def test_model_contract():
    X, y, _ = load_synthetic_noise(n=300)
    fits = dict((name, q) for name, q, _ in forecasts(
        X.iloc[:250], y.iloc[:250].to_numpy(), X.iloc[250:], 0, FAMILIES + ("CatBoost",)))
    assert len(fits) == 16
    for name, q in fits.items():
        assert q.shape == (50, len(TAUS)) and np.isfinite(q).all(), name
        if name != "Dummy" and not name.endswith(" QR"):
            np.testing.assert_allclose(q + q[:, ::-1], 2 * np.tile(q[:, 4:5], (1, 9)), atol=1e-6)
    assert (np.diff(fits["MLP QR"], axis=1) >= 0).all()


def test_calibration_and_crossings():
    raw = np.tile(np.arange(9)[::-1], (10, 1))
    result, ordered = score(np.full(10, 10), raw, np.full(10, 11), raw)
    assert result["crossing"] == 1
    assert (np.diff(ordered, axis=1) >= 0).all()
    assert result["C80"] == 0 and result["Ccal"] == 1
    assert result["Wcal"] == 14


def test_energy_history_respects_gaps_and_holiday_eve():
    from data import features_carga

    hours = pd.date_range("2024-12-01", "2024-12-26", freq="h", tz="Europe/Lisbon")
    frame = pd.DataFrame(dict(instante=hours, hora=hours.hour, dia_semana=hours.day_of_week,
                              mes=hours.month, mw=np.arange(len(hours)), fracao_bt=0.5))
    result = features_carga(frame.drop(index=200))
    assert not result.instante.between(hours[200], hours[368]).any()
    assert result.loc[result.instante.dt.day == 24, "vespera_feriado"].eq(1).all()
    assert (result.mw - result.mw_lag24).eq(24).all()
