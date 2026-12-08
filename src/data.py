import numpy as np
import pandas as pd
import os 
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from scipy.stats import norm
from sklearn.datasets import fetch_california_housing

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


def split(X, y, temporal=False, seed=42):
    """70/15/15 train/val/test. Temporal keeps row order (bike data is sorted by time)."""
    n = len(X)
    idx = np.arange(n) if temporal else np.random.default_rng(seed).permutation(n)
    parts = np.split(idx, [int(0.7 * n), int(0.85 * n)])
    return [(X.iloc[p], y.iloc[p]) for p in parts]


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
    df.sort_values("ts").reset_index(drop=True)

    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24) 
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12) 
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12) 

    y = df["cnt"]
    X = df.drop(columns=["cnt", "casual", "registered", "instant", "dteday"]) 
    return X, y, {"timestamps" : df["ts"]} 



def check_temporal_split(train, val, test, timestamps):

    assert (timestamps[train[0].index]).max() < (timestamps[val[0].index]).min(), "Train timestamps overlap with validation"
    assert timestamps[val[0].index].max() < timestamps[test[0].index].min(), "Validation timestamps overlap with test" 


LOADERS = {"california": load_california, "bike": load_bike_sharing, "synthetic": load_synthetic, "bike_hourly": load_bike_hourly}
