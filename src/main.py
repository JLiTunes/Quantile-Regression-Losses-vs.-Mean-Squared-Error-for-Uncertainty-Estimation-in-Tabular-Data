"""Command-line entry point: pick a dataset and one or more models, then score
every model with the shared metrics in metrics.py."""

import numpy as np
import pandas as pd
import os
import argparse
import time

from data import LOADERS, split
from metrics import crps_from_quantiles, mean_width, picp, pinball_loss, calibration, crossing_rate, mae, rmse, interval_metrics
from mse import fit_gaussian_global, fit_gaussian_hetero 
from quant_reg import TAUS, fit_linear_qr_all
from dummy import fit_dummy
from utils import set_seed
from gbm import fit_lgbm_gaussian, fit_lgbm_hetero, fit_lgbm_quantile

# Model registry. Each model is a fit function with one of these signatures:
#   fit(X_train, y_train, X_test, taus)               -> (n_test, n_taus)
#   fit(X_train, y_train, X_val, y_val, X_test, taus) -> (n_test, n_taus)
# Add a new model here and it appears in the menu and the scores automatically.
MODELS = {
    "1": {
        "name": "Quantile regression",
        "fit": fit_linear_qr_all,
        "needs_val": False,
        "n_models": 9,
    },
    "2": {
        "name": "Gaussian (global sigma)",
        "fit": fit_gaussian_global,
        "needs_val": True,
        "n_models": 1,
    },
    "3": {
        "name": "Gaussian (heteroscedastic)",
        "fit": fit_gaussian_hetero,
        "needs_val": True,
        "n_models": 2,
    },
    "4": {
        "name": "Dummy (empirical quantiles)",
        "fit": fit_dummy,
        "needs_val": False,
        "n_models": 0,
    },
    "5": {
        "name": "LightGBM (squared error + Gaussian)",
        "fit": fit_lgbm_gaussian,
        "needs_val": True,
        "n_models": 1,
    },
    "6": {
        "name": "LightGBM quantile",
        "fit": fit_lgbm_quantile,
        "needs_val": False,
        "n_models": 9,
    },
    "7": {
        "name": "LightGBM (Gaussian heteroscedastic)",
        "fit": fit_lgbm_hetero,
        "needs_val": True,
        "n_models": 2,
    },
}

DATASETS = {
    "1": {"name": "Habitação no Porto", "loader": LOADERS["porto_housing"], "temporal": True},
    "2": {"name": "Ruído urbano no Porto", "loader": LOADERS["porto_noise"], "temporal": True},
    "3": {"name": "Synthetic heteroscedastic", "loader": LOADERS["synthetic"], "temporal": False},
    "4": {"name": "Bike Sharing hourly", "loader": LOADERS["bike_hourly"], "temporal": True},
}
SEED = 0

def fit_and_predict(model, train, val, test, taus=TAUS):
    """Run a model on the standard split and return its (n_test, n_taus) predictions."""
    X_train, y_train = train
    X_val, y_val = val
    X_test, _ = test

    if model["needs_val"]:
        preds = model["fit"](X_train, y_train, X_val, y_val, X_test, taus)
    else:
        preds = model["fit"](X_train, y_train, X_test, taus)

    return np.asarray(preds)


def evaluate(y_true, preds, taus=TAUS):
    """Score a (n_test, n_taus) prediction matrix with every shared metric."""
    y_true = np.asarray(y_true)
    preds = np.asarray(preds)

    # Lowest tau is the lower bound of the central interval, highest the upper bound.
    order = np.argsort(taus)
    lower, upper = preds[:, order[0]], preds[:, order[-1]]

    scores = {f"pinball@{tau:.1f}": pinball_loss(y_true, preds[:, i], tau)
              for i, tau in enumerate(taus)}
    scores["picp"] = picp(y_true, lower, upper)
    scores["mean_width"] = mean_width(lower, upper)
    scores["crps"] = crps_from_quantiles(y_true, preds, taus)

    calib = calibration(y_true, preds)
    scores.update({f"calib@{tau:.1f}": calib[i]
                   for i, tau in enumerate(taus)})
    scores["crossing"] = crossing_rate(preds)

    median = preds[:, 4]
    scores["rmse"] = rmse(y_true, median)
    scores["mae"] = mae(y_true, median)

    scores.update(interval_metrics(y_true, preds))
    
    return scores


def run(dataset_keys, model_keys, seeds):
    """Run every model on every dataset and seed, print and return the scores."""
    rows = []
    preds_dir = os.path.join(os.path.dirname(__file__), "..", "results", "preds")
    os.makedirs(preds_dir, exist_ok=True)
    for seed in seeds:
        set_seed(seed) 
        for dataset_key in dataset_keys:
            dataset = DATASETS[dataset_key]
            X, y, _ = dataset["loader"]()
            train, val, test = split(X, y, temporal=dataset["temporal"], seed=seed)
            if seed == 0:
                np.save(os.path.join(preds_dir, f"d{dataset_key}_ytest_seed0.npy"), np.asarray(test[1]))
            for model_key in model_keys:
                model = MODELS[model_key]
                t0 = time.perf_counter()
                preds = fit_and_predict(model, train, val, test)
                timer = time.perf_counter() - t0
                if seed == 0: 
                    np.save(os.path.join(preds_dir, f"d{dataset_key}_m{model_key}_seed0.npy"), preds)
                scores = evaluate(test[1], preds)
                rows.append({"dataset": dataset["name"], "model": model["name"], "seed": seed, "time": timer, "n_models": model.get("n_models"), **scores})

    table = pd.DataFrame(rows) 
    print()
    print(table.to_string(float_format=lambda value: f"{value:.4f}"))

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "results.csv"), index=False) 
    print(f"\nSaved to {out_dir}/results.csv")

    return table


def main():
    parser = argparse.ArgumentParser(description="Score quantile models on the project datasets.")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    args = parser.parse_args()
    if args.datasets is not None: # if datasets are given on the command line, run them directly, otherwise shows to the interactive menu 
        run(args.datasets, args.models, args.seeds) 
        return 

    print("Datasets:")
    for key, dataset in DATASETS.items():
        print(f"{key}. {dataset['name']}")
    print("0. All datasets")

    dataset_choice = input("Choose 0-4: ").strip()
    if dataset_choice == "0":
        dataset_keys = list(DATASETS)
    elif dataset_choice in DATASETS:
        dataset_keys = [dataset_choice]
    else:
        raise ValueError("Please choose 0, 1, 2, 3, or 4.")

    print("\nModels:")
    for key, model in MODELS.items():
        print(f"{key}. {model['name']}")

    model_keys = [c.strip() for c in input("Choose one or more (comma separated): ").split(",")]
    model_keys = [c for c in model_keys if c]
    unknown = [c for c in model_keys if c not in MODELS]
    if not model_keys or unknown:
        raise ValueError(f"Unknown model choice(s): {', '.join(unknown) if unknown else 'none'}")
    
    run(dataset_keys, model_keys, [SEED])


if __name__ == "__main__":
    main()
