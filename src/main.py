import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
from scipy.stats import norm


def load_california():
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target
    return X, y


def load_bike_sharing():
    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

    with urlopen(url) as response:
        zip_data = ZipFile(BytesIO(response.read()))

    print("Bike Sharing data:")
    print("1. Daily")
    print("2. Hourly")
    choice = input("Choose 1 or 2: ").strip()

    filename = "day.csv" if choice == "1" else "hour.csv"
    df = pd.read_csv(zip_data.open(filename))

    # Remove target and date-related columns from the features.
    y = df["cnt"]
    X = df.drop(columns=["cnt", "dteday"], errors="ignore")

    return X, y


def load_synthetic(n=2000, random_state=42):
    rng = np.random.default_rng(random_state)

    x = rng.uniform(0, 10, n)
    sigma = 0.5 + 0.4 * x
    y = 3 + 2 * x + rng.normal(0, sigma)

    X = pd.DataFrame({"x": x})
    y = pd.Series(y, name="y")

    # True conditional quantile function, useful for evaluation later.
    true_quantile = lambda x, tau: (
        3 + 2 * x + (0.5 + 0.4 * x) * norm.ppf(tau)
    )

    return X, y, true_quantile


# Choose a dataset
print("1. California Housing")
print("2. Bike Sharing")
print("3. Synthetic heteroscedastic data")
print("4. Load all three")

choice = input("Choose 1–4: ").strip()

if choice == "1":
    X, y = load_california()

elif choice == "2":
    X, y = load_bike_sharing()

elif choice == "3":
    X, y, true_quantile = load_synthetic()

elif choice == "4":
    california = load_california()
    bike = load_bike_sharing()
    synthetic = load_synthetic()

else:
    raise ValueError("Please choose 1, 2, 3, or 4.")

print("1. Quantile Regression")
print("2. Linear Regression")
model_choice = input("Choose 1 or 2: ").strip()

if model_choice == "1":
    from quant_reg import run_quantile_regression

    tau = float(input("Enter quantile (0 < tau < 1): ").strip())
    result = run_quantile_regression(X, y, tau=tau)

