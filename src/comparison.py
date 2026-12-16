"""Summaries calculated from held-out predictions, shared by notebook and report."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from benchmark import CASES


def paired_losses(results):
    """Change relative to the conditional-variance model in the same family."""
    frame = results[results.model.str.contains(" ")].copy()
    frame[["family", "method"]] = frame.model.str.split(" ", n=1, expand=True)
    paired = frame.pivot(index=["case", "family", "fold"], columns="method", values="PB")
    by_family = paired.groupby(level=["case", "family"], sort=False)
    means = by_family.mean()
    means["Δ %"] = 100 * (means.QR / means["MSE-X"] - 1)
    means["vitórias QR"] = (paired.QR < paired["MSE-X"]).groupby(level=[0, 1]).sum()
    return means


def day_intervals(details, repetitions=2000):
    """Paired bootstrap of observed days within each fold, retaining all sites."""
    rng = np.random.default_rng(42)
    rows = []
    for case, sample in details.groupby("case"):
        daily = sample.assign(day=sample.time.dt.normalize()).groupby(
            ["fold", "day", "model"]).loss.agg(["sum", "size"]).unstack("model")
        draws = []
        for _, block in daily.groupby(level=0):
            count = block["size"]["LightGBM QR"].to_numpy()
            diff = (block["sum"]["LightGBM QR"] - block["sum"]["LightGBM MSE-X"]).to_numpy()
            indices = rng.integers(len(count), size=(repetitions, len(count)))
            draws.append(diff[indices].sum(1) / count[indices].sum(1))
        lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
        rows.append(dict(caso=case, inferior=lo, superior=hi))
    return pd.DataFrame(rows).set_index("caso")


def noise_by_hour(details):
    noise = details[details.case == "Ruído"].copy()
    noise["hora"] = noise.time.dt.hour
    noise["período"] = np.where(noise.time.dt.day_of_week < 5, "Seg–Sex", "Sáb–Dom")
    noise["cobertura"] = noise.y.between(noise.low, noise.high)
    noise["largura"] = noise.high - noise.low
    return noise.groupby(["model", "período", "hora"])[["cobertura", "largura"]].mean()


def plot_hours(details):
    hourly = noise_by_hour(details)
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.5), sharex=True, sharey="row", layout="constrained")
    colors = {"LightGBM QR": "#007c78", "LightGBM MSE-X": "#ca632a", "LightGBM MSE": "#526387"}
    for col, period in enumerate(("Seg–Sex", "Sáb–Dom")):
        axes[0, col].set_title(period, loc="left")
        axes[0, col].axhline(80, color="grey", ls=":", lw=1)
        for model, color in colors.items():
            curve = hourly.loc[model, period, :]
            axes[0, col].plot(curve.index, curve.cobertura * 100, color=color, label=model)
            axes[1, col].plot(curve.index, curve.largura, color=color)
        axes[1, col].set(xticks=[0, 4, 8, 12, 14, 18, 23], xlabel="Hora do registo")
    axes[0, 0].set_ylabel("Cobertura (%)")
    axes[1, 0].set_ylabel("Largura (dB)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


def decision_cost(details):
    """Illustrative one-hour dispatch: shortages cost nine times the surplus."""
    energy = details[details.case == "Carga"].copy()
    for name in ("median", "high"):
        diff = energy.y - energy[name]
        energy[name] = 9 * diff.clip(lower=0) + (-diff).clip(lower=0)
    return energy.groupby(["model", "fold"])[["median", "high"]].mean().groupby("model").mean()


def plot_pairs(results):
    frame = paired_losses(results).loc[list(CASES[:3])].reset_index()
    matrix = frame.pivot(index="family", columns="case", values="Δ %")[list(CASES[:3])]
    fig, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    for offset, (case, color) in enumerate(zip(matrix, ["#007c78", "#ca632a", "#526387"])):
        ax.scatter(matrix[case], np.arange(len(matrix)) + (offset - 1) * 0.18,
                   color=color, s=35, label=case)
    ax.set(yticks=np.arange(len(matrix)), yticklabels=matrix.index,
           xlabel="Variação da pinball média de QR face a MSE-X (%)")
    ax.axvline(0, color="0.4", lw=1)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return fig
