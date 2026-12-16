"""Paired nine-quantile experiments for the Portugal notebook."""
from time import perf_counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from quantile_forest import RandomForestQuantileRegressor
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from data import (load_carga, load_synthetic_noise,
                  painel_habitacao, temporal_groups)
from metrics import calibration, interval_score, picp, pinball, quantile_crossing_rate
from porto_housing import load_porto_housing
from porto_noise import load_porto_noise

TAUS = np.arange(1, 10) / 10
SEEDS = range(5)
FAMILIES = ("Linear", "Forest", "LightGBM", "MLP")
CASES = ("Ruído", "Anúncios", "Carga", "Rendas", "Normal", "Assimétrico", "Caudas")
NOISE = {"Normal": "gaussian", "Assimétrico": "skewed", "Caudas": "heavy"}


def dataset(case):
    if case == "Ruído":
        return load_porto_noise()
    if case == "Anúncios":
        return load_porto_housing()
    if case == "Carga":
        X, y, meta = load_carga()
        X.index = y.index = pd.DatetimeIndex(meta["instante"])
        keep = X.index.year <= 2025
        return X.loc[keep], y.loc[keep], None
    if case == "Rendas":
        panel = painel_habitacao()
        code = panel.geocod
        panel = panel[code.str.startswith("11A") & code.str.len().eq(9)]
        previous = panel[["geocod", "ano", "renda_m2", "venda_m2"]].copy()
        previous["ano"] += 1
        joined = panel[["geocod", "ano", "renda_m2"]].merge(
            previous, on=["geocod", "ano"], suffixes=("", "_lag"), validate="one_to_one"
        ).dropna().sort_values("ano")
        joined.index = pd.to_datetime(joined.ano.astype(str), format="%Y")
        return joined[["ano", "renda_m2_lag", "venda_m2"]], joined.renda_m2, None
    return load_synthetic_noise(n=3000, noise=NOISE[case])


def folds(X, case):
    """Disjoint test blocks. Sample the same training rows for every competitor."""
    if case in NOISE:
        for seed in SEEDS:
            yield np.split(np.random.default_rng(seed).permutation(len(X)), [2100, 2550])
        return
    if case == "Rendas":
        year = X.index.year
        yield [np.flatnonzero(mask) for mask in (year < 2024, year == 2024, year == 2025)]
        return
    groups = temporal_groups(X)
    days = np.unique(groups)
    cv = TimeSeriesSplit(n_splits=5, test_size=len(days) // 10)
    for seed, (past, future) in enumerate(cv.split(days)):
        cut = int(0.82 * len(past))
        train, calibration, test = [
            np.flatnonzero(np.isin(groups, block)) for block in (past[:cut], past[cut:], future)
        ]
        if len(train) > 10000:
            train = np.sort(np.random.default_rng(seed).choice(train, 10000, replace=False))
        yield train, calibration, test


def neural(X, y, Z, seed, quantiles=False):
    """Two equal hidden layers, with either a point or an ordered output head."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X)
    x = torch.tensor(scaler.transform(X), dtype=torch.float32)
    z = torch.tensor(scaler.transform(Z), dtype=torch.float32)
    scale = max(y.std(), 1e-8)
    target = torch.tensor((y - y.mean()) / scale, dtype=torch.float32)[:, None]
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64),
                          nn.SiLU(), nn.Linear(64, 9 if quantiles else 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    levels = torch.tensor(TAUS, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)

    def predict(batch):
        raw = model(batch)
        if not quantiles:
            return raw
        gaps = nn.functional.softplus(raw[:, 1:])
        center = raw[:, :1]
        lower = center - gaps[:, :4].cumsum(1).flip(1)
        upper = center + gaps[:, 4:].cumsum(1)
        return torch.cat([lower, center, upper], dim=1)

    for _ in range(35):
        for rows in torch.randperm(len(x), generator=generator).split(256):
            error = target[rows] - predict(x[rows])
            if quantiles:
                loss = torch.maximum(levels * error, (levels - 1) * error).mean()
            else:
                loss = error.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        output = predict(z).numpy().astype(float) * scale + y.mean()
    return output if quantiles else output[:, 0]


def fit_linear_qr_all(X_train, y_train, X_test, taus):
    features = StandardScaler().fit(X_train)
    target = StandardScaler().fit(np.asarray(y_train).reshape(-1, 1))
    y_scaled = target.transform(np.asarray(y_train).reshape(-1, 1)).ravel()
    X_train = sm.add_constant(features.transform(X_train), has_constant="add")
    X_test = sm.add_constant(features.transform(X_test), has_constant="add")
    preds = np.zeros((len(X_test), len(taus)))
    for i, tau in enumerate(taus):
        preds[:, i] = sm.QuantReg(y_scaled, X_train).fit(q=tau, max_iter=2000).predict(X_test)
    return preds * target.scale_[0] + target.mean_[0]


def fit(family, X, y, Z, seed, quantiles=False):
    if family == "MLP":
        return neural(X, y, Z, seed, quantiles)
    if family == "Linear":
        if quantiles:
            return fit_linear_qr_all(X, y, Z, TAUS)
        return LinearRegression().fit(X, y).predict(Z)
    if family == "Forest":
        params = dict(n_estimators=80, min_samples_leaf=8, random_state=seed, n_jobs=2)
        if quantiles:
            forest = RandomForestQuantileRegressor(**params, max_samples_leaf=None)
            return forest.fit(X, y).predict(Z, quantiles=TAUS.tolist())
        return RandomForestRegressor(**params).fit(X, y).predict(Z)
    if family == "CatBoost":
        loss = "MultiQuantile:alpha=" + ",".join(map(str, TAUS)) if quantiles else "RMSE"
        model = CatBoostRegressor(loss_function=loss, iterations=150, depth=6, learning_rate=0.06,
                                  verbose=False, random_seed=seed, thread_count=2, allow_writing_files=False)
        return model.fit(X, y).predict(Z)
    if family != "LightGBM":
        raise ValueError(family)
    params = dict(n_estimators=150, learning_rate=0.05, random_state=seed, n_jobs=2, verbosity=-1)
    if quantiles:
        return np.column_stack([
            LGBMRegressor(**params, objective="quantile", alpha=t).fit(X, y).predict(Z)
            for t in TAUS
        ])
    return LGBMRegressor(**params).fit(X, y).predict(Z)


def forecasts(X, y, Z, seed, families):
    yield "Dummy", np.tile(np.quantile(y, TAUS), (len(Z), 1)), 0
    if "laeq_lag1" in X:
        offsets = np.quantile(y - X.laeq_lag1.to_numpy(), TAUS)
        yield "Persistência", Z.laeq_lag1.to_numpy()[:, None] + offsets, 0
    for family in families:
        start = perf_counter()
        mean = fit(family, X, y, pd.concat([X, Z]), seed)
        residual2 = (y - mean[:len(y)]) ** 2
        center = mean[len(y):, None]
        global_q = center + np.sqrt(residual2.mean()) * norm.ppf(TAUS)
        elapsed = perf_counter() - start
        yield family + " MSE", global_q, elapsed
        start = perf_counter()
        variance = fit(family, X, residual2, Z, seed)
        local_q = center + np.sqrt(np.maximum(variance[:, None], 1e-8)) * norm.ppf(TAUS)
        yield family + " MSE-X", local_q, elapsed + perf_counter() - start
        start = perf_counter()
        direct = fit(family, X, y, Z, seed, quantiles=True)
        yield family + " QR", direct, perf_counter() - start


def score(y, raw, calibration_y, calibration_q):
    """Measure raw crossings before rearrangement. Calibrate only the outer interval."""
    q = np.sort(raw, axis=1)
    cal = np.sort(calibration_q, axis=1)
    scores = np.maximum(cal[:, 0] - calibration_y, calibration_y - cal[:, -1])
    rank = int(np.ceil(0.8 * (len(scores) + 1)))
    delta = max(0, np.partition(scores, rank - 1)[rank - 1])
    error = y - q[:, 4]
    losses = pinball(y, q, TAUS)
    metrics = dict(PB=losses.mean(), PB90=losses[-1], MAE=np.abs(error).mean(),
                   RMSE=np.sqrt(np.mean(error**2)), crossing=quantile_crossing_rate(raw),
                   calibration=np.abs(calibration(y, q) - TAUS).mean(),
                   IS=interval_score(y, q[:, 0], q[:, -1]))
    for i in range(4):
        lo, hi = q[:, i], q[:, -1-i]
        level = 80 - 20 * i
        metrics[f"C{level}"] = picp(y, lo, hi)
        metrics[f"W{level}"] = (hi - lo).mean()
    low, high = q[:, 0] - delta, q[:, -1] + delta
    metrics.update(Ccal=picp(y, low, high), Wcal=(high - low).mean(),
                   IScal=interval_score(y, low, high))
    return metrics, q


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_case(case):
    torch.set_num_threads(2)
    X, y, truth = dataset(case)
    families = FAMILIES + ("CatBoost",) if case in CASES[:3] else FAMILIES
    if case == "Rendas":
        families = ("Linear", "Forest")
    records, diagnostics = [], []
    for seed, (train, cal, test) in enumerate(folds(X, case)):
        if case not in NOISE:
            assert X.index[train].max() < X.index[cal].min() <= X.index[cal].max() < X.index[test].min()
        Z = X.iloc[np.r_[cal, test]]
        observed = y.iloc[test].to_numpy()
        if truth:
            oracle = np.column_stack([truth(X.iloc[test], t) for t in TAUS])
        for name, raw, seconds in forecasts(X.iloc[train], y.iloc[train].to_numpy(), Z, seed, families):
            assert raw.shape == (len(Z), 9) and np.isfinite(raw).all()
            metrics, q = score(observed, raw[len(cal):], y.iloc[cal].to_numpy(), raw[:len(cal)])
            if truth:
                metrics["oracle"] = np.abs(q - oracle).mean()
            records.append(dict(case=case, model=name, fold=seed, total=len(X), train=len(train),
                                cal=len(cal), test=len(test), seconds=seconds, **metrics))
            if case in CASES[:3] and name in ("LightGBM QR", "LightGBM MSE-X", "LightGBM MSE", "Persistência"):
                error = observed[:, None] - q
                loss = np.maximum(TAUS * error, (TAUS - 1) * error).mean(1)
                diagnostics.append(pd.DataFrame(dict(case=case, model=name, fold=seed,
                    time=X.index[test].tz_localize(None), y=observed, low=q[:, 0],
                    median=q[:, 4], high=q[:, -1], loss=loss)))
    details = pd.concat(diagnostics, ignore_index=True) if diagnostics else pd.DataFrame()
    return pd.DataFrame(records), details
