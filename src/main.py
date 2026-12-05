"""Command-line entry point: pick a dataset and one or more models, then score
every model with the shared metrics in metrics.py."""

import numpy as np
import pandas as pd

from data import LOADERS, split
from metrics import crps_from_quantiles, mean_width, picp, pinball_loss
from mse import fit_gaussian_global, fit_gaussian_hetero
from quant_reg import TAUS, fit_linear_qr_all
from dummy import fit_dummy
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
    },
    "2": {
        "name": "Gaussian (global sigma)",
        "fit": fit_gaussian_global,
        "needs_val": True,
    },
    "3": {
        "name": "Gaussian (heteroscedastic)",
        "fit": fit_gaussian_hetero,
        "needs_val": True,
    },
    "4": {
        "name": "Dummy (empirical quantiles)",
        "fit": fit_dummy,
        "needs_val": False,
    },
    "5": {
        "name": "LightGBM (squared error + Gaussian)",
        "fit": fit_lgbm_gaussian,
        "needs_val": True,
    },
    "6": {
        "name": "LightGBM quantile",
        "fit": fit_lgbm_quantile,
        "needs_val": False,
    },
    "7": {
        "name": "LightGBM (Gaussian heteroscedastic)",
        "fit": fit_lgbm_hetero,
        "needs_val": True,
    },
}

# Bike sharing rows are ordered by time, so it gets a temporal split.
DATASETS = {
    "1": {"name": "California Housing", "loader": LOADERS["california"], "temporal": False},
    "2": {"name": "Bike Sharing", "loader": LOADERS["bike"], "temporal": True},
    "3": {"name": "Synthetic heteroscedastic", "loader": LOADERS["synthetic"], "temporal": False},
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

    return scores


def main():
    print("Datasets:")
    for key, dataset in DATASETS.items():
        print(f"{key}. {dataset['name']}")
    print("4. All datasets")

    dataset_choice = input("Choose 1-4: ").strip()
    if dataset_choice == "4":
        dataset_keys = list(DATASETS)
    elif dataset_choice in DATASETS:
        dataset_keys = [dataset_choice]
    else:
        raise ValueError("Please choose 1, 2, 3, or 4.")

    print("\nModels:")
    for key, model in MODELS.items():
        print(f"{key}. {model['name']}")

    model_keys = [c.strip() for c in input("Choose one or more (comma separated): ").split(",")]
    model_keys = [c for c in model_keys if c]
    unknown = [c for c in model_keys if c not in MODELS]
    if not model_keys or unknown:
        raise ValueError(f"Unknown model choice(s): {', '.join(unknown) if unknown else 'none'}")

    rows = {}
    for dataset_key in dataset_keys:
        dataset = DATASETS[dataset_key]
        X, y, _ = dataset["loader"]()
        train, val, test = split(X, y, temporal=dataset["temporal"], seed=SEED)

        for model_key in model_keys:
            model = MODELS[model_key]
            preds = fit_and_predict(model, train, val, test)
            scores = evaluate(test[1], preds)
            rows[f"{model['name']} | {dataset['name']}"] = pd.Series(scores)

    table = pd.DataFrame(rows).T
    print()
    print(table.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
