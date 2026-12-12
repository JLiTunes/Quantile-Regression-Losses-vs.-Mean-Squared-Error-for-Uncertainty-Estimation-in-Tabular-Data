import numpy as np
import pandas as pd
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from scipy.stats import norm
from sklearn.datasets import fetch_california_housing

from porto_housing import load_porto_housing
from porto_noise import load_porto_noise

BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def load_california():
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    return X, y, None


def load_bike_sharing(freq="daily"):
    with urlopen(BIKE_URL) as r:
        zf = ZipFile(BytesIO(r.read()))
    df = pd.read_csv(zf.open("day.csv" if freq == "daily" else "hour.csv"))
    y = df["cnt"]
    # casual + registered = cnt (leakage); instant is just a row counter
    X = df.drop(columns=["cnt", "casual", "registered", "instant", "dteday"])
    return X, y, None


def load_synthetic(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 3 + 2 * x + rng.normal(0, 0.5 + 0.4 * x)
    true_q = lambda x, tau: 3 + 2 * x + (0.5 + 0.4 * x) * norm.ppf(tau)
    return pd.DataFrame({"x": x}), pd.Series(y, name="y"), true_q


LOADERS = {
    "california": load_california,
    "bike": load_bike_sharing,
    "porto_housing": load_porto_housing,
    "porto_noise": load_porto_noise,
    "synthetic": load_synthetic,
}


def temporal_groups(X):
    """Keep observations from the same date together in chronological splits."""
    if not isinstance(X.index, pd.DatetimeIndex):
        return np.arange(len(X))
    if not X.index.is_monotonic_increasing or X.index.hasnans:
        raise ValueError("A temporal dataset must have a sorted, complete date index.")
    return X.index.normalize().factorize()[0]


def split(X, y, temporal=False, seed=42):
    """70/15/15 train/val/test by day for temporal datasets, by row otherwise."""
    if temporal:
        groups = temporal_groups(X)
        dates = np.unique(groups)
        n = len(dates)
        parts = [np.flatnonzero(np.isin(groups, block))
                 for block in np.split(dates, [int(0.7 * n), int(0.85 * n)])]
    else:
        n = len(X)
        order = np.random.default_rng(seed).permutation(n)
        parts = np.split(order, [int(0.7 * n), int(0.85 * n)])
    return [(X.iloc[part], y.iloc[part]) for part in parts]
