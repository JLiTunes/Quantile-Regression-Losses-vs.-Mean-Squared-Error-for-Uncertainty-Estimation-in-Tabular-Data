import numpy as np
import pandas as pd
import os 
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from scipy.stats import norm, t
from sklearn.datasets import fetch_california_housing

from porto_housing import load_porto_housing
from porto_noise import load_porto_noise

BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

def load_california():
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    return X, y, {"target_cap": 5.0, "n_capped": int((y >= 5.0).sum())}


def load_bike_sharing(freq="daily"):
    df = read_bike("day.csv" if freq == "daily" else "hour.csv")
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


NOISE_QUANTILE = {
    "gaussian": lambda tau: norm.ppf(tau),
    "skewed": lambda tau: -np.log(1 - tau) - 1,
    "heavy": lambda tau: t.ppf(tau, 3),
}


def load_synthetic_noise(n=2000, noise = "gaussian", seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n,5))

    def mean_and_scale(X):
        m = 3 + 2 * X[:, 0] + np.sin(2 * np.pi * X[:, 1]) #media com parte linear e nao linear
        s = 0.2 + 0.8 * X[:, 0] #escala heteroscedástica, o ruído cresce com x0
        return m, s

    if noise == "gaussian": 
        eps = rng.normal(size=n)
    elif noise == "skewed": 
        eps = rng.exponential(size=n) -1
    elif noise == "heavy": 
        eps = rng.standard_t(3, size=n)
    else:
        raise ValueError(f"unknown noise: {noise}")
    
    mu, s = mean_and_scale(X)
    y = mu + s * eps

    def true_q(X, tau):
        mu, s = mean_and_scale(np.asarray(X))
        return mu + s * NOISE_QUANTILE[noise](tau) 

    columns = [f"x{i}" for i in range(5)]
    return pd.DataFrame(X, columns=columns), pd.Series(y, name="y"), true_q


def read_bike(filename):
    path = os.path.join(DATA_DIR, filename)

    # download once and keep a local copy, so later runs work offline
    if not os.path.exists(path): 
        os.makedirs(DATA_DIR, exist_ok=True)
        with urlopen(BIKE_URL) as r:
            zf = ZipFile(BytesIO(r.read()))
        zf.extract("day.csv", DATA_DIR)
        zf.extract("hour.csv", DATA_DIR)
    df = pd.read_csv(path) 
    return df 


def load_bike_hourly():
    df = read_bike("hour.csv")
    ts = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df["ts"] = ts
    df = df.sort_values("ts").reset_index(drop=True)

    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24) 
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12) 
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12) 

    y = df["cnt"]
    X = df.drop(columns=["cnt", "casual", "registered", "instant", "dteday", "ts"]) 
    return X, y, {"timestamps" : df["ts"]} 


def check_temporal_split(train, val, test, timestamps):

    assert (timestamps[train[0].index]).max() < (timestamps[val[0].index]).min(), "Train timestamps overlap with validation"
    assert timestamps[val[0].index].max() < timestamps[test[0].index].min(), "Validation timestamps overlap with test"


LOADERS = {
    "california": load_california,
    "bike": load_bike_sharing,
    "porto_housing": load_porto_housing,
    "porto_noise": load_porto_noise,
    "synthetic": load_synthetic,
    "synthetic_noise": load_synthetic_noise,
    "bike_hourly": load_bike_hourly,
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
