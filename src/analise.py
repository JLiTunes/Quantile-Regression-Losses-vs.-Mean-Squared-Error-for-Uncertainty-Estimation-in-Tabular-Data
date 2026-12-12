"""Análise para o notebook: só o necessário para responder às perguntas da proposta."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

from data import split, temporal_groups
from main import DATASETS, MODELS, evaluate, fit_and_predict
from quant_reg import TAUS

# chave no main.py -> (nome curto, cor, traço). Cor = tipo de intervalo; traço = linear / árvores.
STYLE = {
    "1": ("QR linear", "#2a78d6", "-"),
    "2": ("MSE linear, σ global", "#eda100", "-"),
    "3": ("MSE linear, σ(x)", "#1baf7a", "-"),
    "6": ("QR LightGBM", "#2a78d6", "--"),
    "5": ("MSE LightGBM, σ global", "#eda100", "--"),
    "7": ("MSE LightGBM, σ(x)", "#1baf7a", "--"),
    "4": ("Dummy", "#8a8a85", ":"),
}
ORDER = [v[0] for v in STYLE.values()]
LOOK = {v[0]: dict(color=v[1], ls=v[2]) for v in STYLE.values()}
PERSISTENCE = "Persistência"
LOOK[PERSISTENCE] = dict(color="#626269", ls=":")
NOISE_DATASET = DATASETS["2"]["name"]
MID = len(TAUS) // 2
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
_cache = {}


def load(key):
    if key not in _cache:
        _cache[key] = DATASETS[key]["loader"]()
    return _cache[key]


def splits(key, n_runs=3):
    """Janelas crescentes por dia para dados temporais e divisões 70/15/15 para o controlo."""
    X, y, _ = load(key)
    if not DATASETS[key]["temporal"]:
        for seed in range(n_runs):
            yield split(X, y, seed=seed)
        return
    groups = temporal_groups(X)
    dates = np.unique(groups)
    for past, test in TimeSeriesSplit(n_splits=n_runs, test_size=int(0.1 * len(dates))).split(dates):
        cut = int(0.82 * len(past))  # últimos 18% dos dias anteriores para validação
        parts = [np.flatnonzero(np.isin(groups, block)) for block in (past[:cut], past[cut:], test)]
        yield [(X.iloc[part], y.iloc[part]) for part in parts]


def _persistence(val, test):
    X_val, y_val = val
    offsets = np.quantile(y_val.to_numpy() - X_val["laeq_lag1"].to_numpy(), TAUS)
    return test[0]["laeq_lag1"].to_numpy()[:, None] + offsets


def _record(rows, preds, dataset, name, fold, test, predictions, seconds):
    X, y = test[0], test[1].to_numpy()
    scores = evaluate(y, predictions)
    error = y - predictions[:, MID]
    rows.append({"dataset": dataset, "modelo": name, "run": fold, **scores,
                 "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
                 "crossing": (np.diff(predictions, axis=1) < 0).any(axis=1).mean(), "tempo": seconds})
    preds[dataset, name, fold] = X, y, predictions


@threadpool_limits.wrap(limits=2, user_api="blas")
def run(n_runs=3):
    rows, preds = [], {}
    for key, d in DATASETS.items():
        for i, (train, val, test) in enumerate(splits(key, n_runs)):
            for mk, (name, *_) in STYLE.items():
                start = time.perf_counter()
                p = fit_and_predict(MODELS[mk], train, val, test)
                _record(rows, preds, d["name"], name, i, test, p, time.perf_counter() - start)
            if d["name"] == NOISE_DATASET:
                start = time.perf_counter()
                p = _persistence(val, test)
                _record(rows, preds, d["name"], PERSISTENCE, i, test, p, time.perf_counter() - start)
    return pd.DataFrame(rows), preds


def _md(lines):
    display(Markdown("\n".join(lines)))


def _means(r):
    return r.groupby(["dataset", "modelo"], sort=False).mean(numeric_only=True)


def dataset_table():
    info = {"1": ("preço pedido no anúncio (€)", "temporal por dia"),
            "2": ("LAeq da hora seguinte (dB)", "temporal por dia"),
            "3": ("valor gerado: 3 + 2x + ruído", "aleatória")}
    rows = []
    for k, d in DATASETS.items():
        X, y, _ = load(k)
        dec = 0 if y.abs().mean() > 100 else 2
        rows.append({"dataset": d["name"], "o que se prevê (y)": info[k][0], "exemplos": f"{len(X)}",
                     "variáveis de entrada": f"{X.shape[1]}", "mínimo de y": f"{y.min():.{dec}f}",
                     "mediana de y": f"{y.median():.{dec}f}", "máximo de y": f"{y.max():.{dec}f}",
                     "divisão": info[k][1]})
    return pd.DataFrame(rows).set_index("dataset").T


def plot_noise(n_runs=3):
    """Resíduos de uma regressão linear: mostram o ruído que os intervalos têm de descrever."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(13, 6), squeeze=False)
    for j, (k, d) in enumerate(DATASETS.items()):
        (X, y), _, _ = next(splits(k, n_runs))
        fit = LinearRegression().fit(X, y).predict(X)
        res = y.to_numpy() - fit
        axes[0, j].scatter(fit, res, s=4, alpha=0.25)
        axes[0, j].axhline(0, c="k", lw=1)
        axes[0, j].set(title=d["name"], xlabel="previsão", ylabel="resíduo")
        axes[1, j].hist(res, bins=40, density=True, alpha=0.7)
        g = np.linspace(res.min(), res.max(), 200)
        axes[1, j].plot(g, np.exp(-0.5 * (g / res.std()) ** 2) / (res.std() * np.sqrt(2 * np.pi)), c="k")
        axes[1, j].set(xlabel="resíduo (linha: normal)", ylabel="densidade")
    fig.tight_layout()


def noise_profile(n_runs=3):
    """Explore hour and day effects using the first training block only."""
    (X, y), _, _ = next(splits("2", n_runs))
    time = X.index
    samples = pd.DataFrame({
        "hora": time.hour,
        "dia": time.day_of_week,
        "dia útil": time.day_of_week < 5,
        "LAeq": y.to_numpy(),
        "erro": y.to_numpy() - X["laeq_lag1"].to_numpy(),
    })

    errors = samples.groupby(["dia útil", "hora"])["erro"]
    spread = (errors.quantile(0.75) - errors.quantile(0.25)).unstack("dia útil")
    ax = spread.rename(columns={True: "Dias úteis", False: "Fim de semana"}).plot(
        figsize=(9, 3.5), xticks=range(0, 24, 2), ylabel="Amplitude interquartil (dB)",
        title="Dispersão do erro da última hora por tipo de dia",
    )
    ax.set_xlabel("Hora registada no ficheiro")

    checks = samples[samples["hora"].isin([4, 14]) & samples["dia"].isin([0, 6])].copy()
    checks["dia"] = checks["dia"].map({0: "Segunda-feira", 6: "Domingo"})
    return checks.groupby(["hora", "dia"]).agg(
        n=("LAeq", "size"),
        laeq_mediano=("LAeq", "median"),
        iqr_erro=("erro", lambda error: error.quantile(0.75) - error.quantile(0.25)),
    ).round(2)


def plot_noise_intervals(preds):
    """Coverage and interval width by recorded hour, pooled over future test blocks."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey="row", layout="constrained")
    models = ("QR LightGBM", "MSE LightGBM, σ global", "MSE LightGBM, σ(x)", PERSISTENCE)
    for model in models:
        blocks = []
        for (dataset, name, _), (X, y, quantiles) in preds.items():
            if dataset == NOISE_DATASET and name == model:
                # Use ordered quantiles here so width is meaningful even when estimates cross.
                p = np.sort(quantiles, axis=1)
                blocks.append(pd.DataFrame({"hora": X.index.hour, "util": X.index.day_of_week < 5,
                                            "cobertura": (y >= p[:, 0]) & (y <= p[:, -1]),
                                            "largura": p[:, -1] - p[:, 0]}))
        profile = pd.concat(blocks).groupby(["util", "hora"]).mean()
        for column, workday in enumerate((True, False)):
            profile_day = profile.loc[workday]
            axes[0, column].plot(profile_day.index, profile_day["cobertura"], label=model, **LOOK[model])
            axes[1, column].plot(profile_day.index, profile_day["largura"], **LOOK[model])
    for column, title in enumerate(("Dias úteis", "Fim de semana")):
        axes[0, column].set_title(title)
        axes[0, column].axhline(0.8, c="k", ls="--", lw=1)
        axes[1, column].set(xlabel="Hora registada no ficheiro", xticks=range(0, 24, 2))
    axes[0, 0].set_ylabel("Cobertura (PICP)")
    axes[1, 0].set_ylabel("Largura média (dB)")
    axes[0, 1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))


def table(results, dataset):
    """Média ± desvio padrão; ★ marca o melhor modelo de cada coluna (o Dummy não conta)."""
    cols = {"MAE": "MAE ↓", "RMSE": "RMSE ↓", "crps": "Pinball média ↓", "picp": "PICP (→ 0.80)", "mean_width": "largura"}
    g = results[results.dataset == dataset].groupby("modelo")[list(cols)]
    names = [name for name in (*ORDER, PERSISTENCE) if name in g.groups]
    m, s = g.mean().loc[names], g.std().loc[names]
    dec = 0 if m.MAE.max() > 100 else 3
    out = pd.DataFrame(index=pd.Index(names, name="modelo"))
    for c, label in cols.items():
        d = 3 if c == "picp" else dec
        text = [f"{m.loc[i, c]:.{d}f} ± {s.loc[i, c]:.{d}f}" for i in names]
        if c != "mean_width":  # largura sozinha não diz qual é melhor
            score = m[c].drop("Dummy")
            best = (score - 0.8).abs().idxmin() if c == "picp" else score.idxmin()
            text[names.index(best)] += " ★"
        out[label] = text
    return out


def plot_coverage_width(results):
    names = results.dataset.unique()
    fig, axes = plt.subplots(1, len(names), figsize=(13, 4), squeeze=False)
    m = _means(results)
    for ax, d in zip(axes[0], names):
        for name in ORDER[:-1]:  # o dummy é muito largo e esmagaria a escala
            r = m.loc[(d, name)]
            ax.scatter(r.mean_width, r.picp, s=90, color=LOOK[name]["color"],
                       marker="o" if LOOK[name]["ls"] == "-" else "^", label=name)
        ax.axhline(0.8, c="k", ls="--", lw=1)
        ax.set(title=d, xlabel="largura média", ylabel="cobertura (PICP)")
    axes[0, -1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()


def _curves(results, preds, value, ylabel, ref=None, x=TAUS, xlabel="τ"):
    names = results.dataset.unique()
    fig, axes = plt.subplots(1, len(names), figsize=(13, 4), squeeze=False)
    for ax, d in zip(axes[0], names):
        for name in ORDER[:-1]:
            v = np.mean([value(y, p) for (dd, m, _), (_, y, p) in preds.items() if dd == d and m == name], axis=0)
            ax.plot(x, v, marker=".", label=name, **LOOK[name])
        if ref is not None:
            ax.plot(x, ref, c="k", lw=1, label="ideal")
        ax.set(title=d, xlabel=xlabel, ylabel=ylabel)
    axes[0, -1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()


def plot_calibration(results, preds):
    _curves(results, preds, lambda y, p: (y[:, None] <= p).mean(axis=0), "fração observada abaixo", ref=TAUS)


def plot_conditional(results, preds, bins=5):
    def cover(y, p):
        groups = np.array_split(np.argsort(p[:, MID]), bins)
        return [((y[g] >= p[g, 0]) & (y[g] <= p[g, -1])).mean() for g in groups]
    x = np.arange(1, bins + 1)
    _curves(results, preds, cover, "cobertura", ref=np.full(bins, 0.8), x=x, xlabel="grupo (previsão baixa → alta)")


def plot_synthetic(preds):
    true_q = load("3")[2]
    name = DATASETS["3"]["name"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, ORDER[:-1]):
        X, y, p = preds[(name, m, 0)]
        x = X["x"].to_numpy()
        o = np.argsort(x)
        ax.scatter(x, y, s=5, alpha=0.3, c="#555")
        ax.fill_between(x[o], p[o, 0], p[o, -1], alpha=0.35, color=LOOK[m]["color"])
        for t in (TAUS[0], TAUS[-1]):
            ax.plot(x[o], true_q(x[o], t), "k--", lw=1)
        ax.set_title(m)
    fig.tight_layout()


def true_error(preds):
    true_q = load("3")[2]
    rows = [{"modelo": m, "erro": np.abs(p - np.column_stack([true_q(X["x"].to_numpy(), t) for t in TAUS])).mean()}
            for (d, m, _), (X, _, p) in preds.items() if d == DATASETS["3"]["name"]]
    return pd.DataFrame(rows).groupby("modelo").erro.agg(["mean", "std"]).loc[ORDER].round(3)


PAIRS = [("QR linear", "MSE linear, σ global"), ("QR linear", "MSE linear, σ(x)"),
         ("QR LightGBM", "MSE LightGBM, σ global"), ("QR LightGBM", "MSE LightGBM, σ(x)")]


def head_to_head(results):
    """Comparação central: QR contra MSE, no mesmo tipo de modelo e nos mesmos splits."""
    rows = []
    for d in results.dataset.unique():
        r = results[results.dataset == d]
        crps = r.pivot(index="run", columns="modelo", values="crps")
        picp = r.groupby("modelo").picp.mean()
        for qr, mse in PAIRS:
            diff = 100 * (crps[qr].mean() / crps[mse].mean() - 1)
            wins, n = int((crps[qr] < crps[mse]).sum()), len(crps)
            verdict = "QR melhor" if diff < -1 and wins >= n - 1 else "MSE melhor" if diff > 1 and wins <= 1 else "sem diferença clara"
            rows.append({"dataset": d, "comparação": f"{qr}  vs  {mse}", "Δ Pinball (%)": round(diff, 1),
                         "splits ganhos por QR": f"{wins}/{n}", "PICP QR": round(picp[qr], 3),
                         "PICP MSE": round(picp[mse], 3), "veredicto (pinball)": verdict})
    return pd.DataFrame(rows).set_index(["dataset", "comparação"])


def cost_table(results):
    g = results.groupby("modelo")[["crossing", "tempo"]].mean().loc[ORDER[:-1]]
    return pd.DataFrame({"exemplos com crossing": g.crossing.map("{:.1%}".format),
                         "tempo médio por treino (s)": g.tempo.map("{:.3f}".format)})


def sorting_effect(preds):
    rows = []
    for (d, m, _), (_, y, p) in preds.items():
        if m.startswith("QR"):
            a, b = evaluate(y, p), evaluate(y, np.sort(p, axis=1))
            rows.append({"dataset": d, "modelo": m, "Pinball original": a["crps"], "Pinball ordenada": b["crps"],
                         "PICP original": a["picp"], "PICP ordenado": b["picp"]})
    return pd.DataFrame(rows).groupby(["dataset", "modelo"], sort=False).mean().round(4)


def discussion(results, preds):
    """Discussão escrita a partir dos números desta execução."""
    m = _means(results)
    h = head_to_head(results)
    err = true_error(preds)["mean"].drop("Dummy").sort_values()
    out = []
    for d in results.dataset.unique():
        t = m.loc[d].drop("Dummy")
        dummy = m.loc[(d, "Dummy")].crps
        best = t.crps.idxmin()
        v = h.loc[d]["veredicto (pinball)"].value_counts()
        out += [f"### {d}",
                f"A menor pinball média é de **{best}** ({t.crps[best]:.3f}; dummy: {dummy:.3f}), com cobertura {t.picp[best]:.2f}. "
                f"Nas quatro comparações diretas, a regressão quantílica é melhor em {v.get('QR melhor', 0)}, "
                f"o MSE em {v.get('MSE melhor', 0)} e não há diferença clara em {v.get('sem diferença clara', 0)}."]
        bad = t[(t.picp - 0.8).abs() > 0.05]
        out.append("Todos os modelos têm cobertura a menos de 5 pontos dos 80%." if bad.empty else
                   "Cobertura a mais de 5 pontos dos 80%: " + ", ".join(f"{i} ({v:.2f})" for i, v in bad.picp.items()) + ".")
        gain = 100 * (t.crps[["QR LightGBM", "MSE LightGBM, σ global", "MSE LightGBM, σ(x)"]].min()
                      / t.crps[["QR linear", "MSE linear, σ global", "MSE linear, σ(x)"]].min() - 1)
        out.append(f"O melhor LightGBM tem pinball média {abs(gain):.1f}% {'inferior' if gain < 0 else 'superior'} "
                   "ao do melhor modelo linear.")
        out.append("")
    out += ["### Verdade conhecida (sintético)",
            f"**{err.index[0]}** é o mais próximo dos quantis verdadeiros (erro {err.iloc[0]:.3f}) e "
            f"**{err.index[-1]}** o mais afastado ({err.iloc[-1]:.3f})."]
    _md(out)
