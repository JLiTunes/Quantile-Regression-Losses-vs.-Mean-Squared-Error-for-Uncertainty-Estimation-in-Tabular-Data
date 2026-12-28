"""Executa a experiência e produz as tabelas e figuras do relatório final.

Uso (a partir da raiz do projeto):
    python src/main.py            # treina os 3 casos, imprime tabelas e gera figuras/
    python src/main.py Carga      # treina só um caso (guarda cache em data/)
    python src/main.py --figuras  # reutiliza a cache e regenera tabelas e figuras/
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import CASES, load_dataset, split
from metrics import (
    P50, P90, TAUS, bootstrap_ci, coverage_tests, crossing_rate,
    interval_scores, pinball, purchase_cost, reserve_cost,
)
from models import (
    LGB, LGB_MAE, LINEAR, LQR, MLP, MLPQ, MODEL_ORDER, MULTI, QR, QRF, RF,
    calibrate, fit_all_models,
)

ROOT = Path(__file__).resolve().parent.parent
CACHE, FIGURES = ROOT / "data", ROOT / "figuras"
TEAL, NAVY, ORANGE = "#00796E", "#183652", "#C55223"

FAMILY_PAIRS = (
    ("Linear", LINEAR, QR),
    ("Floresta", RF, QRF),
    ("LightGBM", LGB, LQR),
    ("MLP", MLP, MLPQ),
)


# --------------------------------------------------------------------------- #
# Execução e agregação de resultados
# --------------------------------------------------------------------------- #
def _keys(result: dict, model: str) -> list[str]:
    """Chaves guardadas para um modelo (1 na maioria; 3 seeds nas MLP)."""
    return [k for k in result["q"] if k.split("#")[0] == model]


def _group_ids(X_test: pd.DataFrame, case: str):
    """Identificador de entidade para que Christoffersen não cruze sensores/ULS."""
    if case == "Urgências":
        return X_test["uls"].to_numpy()
    if case == "Ruído":
        sensor_cols = [c for c in X_test.columns if c.startswith("sensor_")]
        # Como `drop_first=True` omitiu o 1.º sensor, a sua coluna é 1 − soma das restantes.
        one_hot = np.column_stack([
            1.0 - X_test[sensor_cols].sum(axis=1).to_numpy(),
            X_test[sensor_cols].to_numpy(),
        ])
        return np.argmax(one_hot, axis=1)
    return None


def _mean_pinball(result: dict, model: str) -> np.ndarray:
    """Perda pinball por observação (média das seeds no caso das MLP)."""
    y = result["y"].to_numpy(float)
    return np.mean([pinball(y, result["q"][k]) for k in _keys(result, model)], axis=0)


def train_case(case: str, n_jobs: int = 1) -> dict:
    """Treina os 12 modelos, mede cruzamentos, calibra e guarda cache em `data/`."""
    X, y = load_dataset(case)
    a, b = split(X.index, case)
    preds, timings = fit_all_models(X.iloc[:a], y.iloc[:a].to_numpy(float), X.iloc[a:], n_jobs=n_jobs)

    cal, cross = {}, {}
    for name, q in preds.items():
        if q.shape != (len(X) - a, len(TAUS)) or not np.isfinite(q).all():
            raise ValueError(f"Previsões inválidas para {case}, {name}")
        cross[name] = crossing_rate(q[b - a:])
        cal[name] = calibrate(np.sort(q, axis=1), y.iloc[a:b])

    result = {
        "sizes": (a, b - a, len(X) - b),
        "freq": "M" if case == "Urgências" else "h",
        "skew": float(y.skew()),
        "y": y.iloc[b:],
        "groups": _group_ids(X.iloc[b:], case),
        "q": cal,
        "cross": cross,
        "timings": timings,
    }
    CACHE.mkdir(exist_ok=True)
    with open(CACHE / f"{case}.pkl", "wb") as f:
        pickle.dump(result, f)
    print(f"[ok] {case}: " + ", ".join(f"{k}={v:.1f}s" for k, v in timings.items()), flush=True)
    return result


def model_table(result: dict) -> pd.DataFrame:
    """Tabela de métricas, testes de cobertura, cruzamento e tempo por modelo."""
    rows = {}
    for model in MODEL_ORDER:
        ks = _keys(result, model)
        metrics = pd.DataFrame([interval_scores(result["y"], result["q"][k]) for k in ks]).mean()
        tests = np.array([
            coverage_tests(result["y"], result["q"][k], freq=result["freq"], groups=result["groups"])
            for k in ks
        ])
        rows[model] = {
            "pinball": metrics["pinball"],
            "cob": metrics["cob"],
            "largura": metrics["largura"],
            "winkler": metrics["winkler"],
            "p_kupiec": tests[:, 0].mean(),
            "p_christ": tests[:, 1].mean(),
            "cruz_%": float(np.mean([result["cross"][k] for k in ks])),
            "tempo_s": result["timings"].get(model, 0.0),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# Figuras do relatório final (guardadas em `figuras/`)
# --------------------------------------------------------------------------- #
def _save_fig(fig, filename: str):
    FIGURES.mkdir(exist_ok=True)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES / filename, dpi=220)
    plt.close(fig)


def plot_compra(load_result: dict) -> pd.DataFrame:
    """Poupança do LightGBM quantílico face ao P50 e ao quantil gaussiano."""
    y = load_result["y"].to_numpy(float)
    p50 = load_result["q"][LGB][:, P50]
    prices = [30, 50, 100, 200, 300, 500, 1000]
    rows = []
    for price in prices:
        j = int(np.argmin(np.abs(TAUS - price / (price + 10.0))))
        m, g, q = (purchase_cost(y, v, price) for v in (p50, load_result["q"][LGB][:, j], load_result["q"][LQR][:, j]))
        rows.append((m.mean(), g.mean(), q.mean(), *bootstrap_ci(g - q, load_result["y"].index)))
    df = pd.DataFrame(rows, index=prices, columns=["p50", "gauss", "qr", "ic_inf", "ic_sup"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
    x = np.arange(len(df))
    ax1.plot(x, df["p50"] - df["qr"], color=TEAL, marker="o")
    ax1.set_title("Face a comprar o P50", loc="left")
    diff = df["gauss"] - df["qr"]
    ax2.errorbar(x, diff, yerr=[diff - df["ic_inf"], df["ic_sup"] - diff], color=ORANGE, marker="o", capsize=3)
    ax2.axhline(0, color=NAVY, lw=1)
    ax2.set_title("Face ao quantil gaussiano (IC 95%)", loc="left")
    for ax in (ax1, ax2):
        ax.set(xticks=x, xticklabels=prices, xlabel="Custo da falta (€/MWh)", ylabel="Poupança (€/h)")
    _save_fig(fig, "energia_compra_justa.png")
    return df


def plot_ruido(noise_result: dict):
    """Comparação da perda pinball média por família no ruído urbano."""
    fig, ax = plt.subplots(figsize=(5.2, 2.9), layout="constrained")
    x = np.arange(len(FAMILY_PAIRS))
    for offset, idx, color, label in [(-0.19, 1, ORANGE, "MSE + σ(x)"), (0.19, 2, TEAL, "Quantílico")]:
        vals = [_mean_pinball(noise_result, p[idx]).mean() for p in FAMILY_PAIRS]
        bars = ax.bar(x + offset, vals, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set(xticks=x, xticklabels=[p[0] for p in FAMILY_PAIRS], ylabel="Pinball média (dB)")
    ax.margins(y=0.18)
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, "ruido_decomposicao.png")


def plot_urgencias(urg_result: dict):
    """Custo de planear urgências para o quantil ótimo r / (r + 1)."""
    y = urg_result["y"].to_numpy(float)
    ratios = [1, 2, 3, 5, 9]
    fig, ax = plt.subplots(figsize=(4.4, 2.6), layout="constrained")
    for model, color, label in [(LGB, ORANGE, "LightGBM σ(x)"), (LQR, TEAL, "LightGBM QR"), (MULTI, NAVY, "CatBoost Multi")]:
        costs = [
            purchase_cost(y, urg_result["q"][model][:, int(np.argmin(np.abs(TAUS - r / (r + 1.0))))], r, surplus=1.0).mean()
            for r in ratios
        ]
        ax.plot(ratios, costs, color=color, marker="o", ms=4, label=label)
    ax.set(xticks=ratios, xlabel="Custo de faltar / custo de sobrar", ylabel="Custo por ULS e mês")
    ax.legend(frameon=False, fontsize=8)
    _save_fig(fig, "urgencias_custo.png")


# --------------------------------------------------------------------------- #
# Impressão de tabelas e geração das figuras
# --------------------------------------------------------------------------- #
def report_outputs():
    """Carrega os resultados em cache, imprime todas as tabelas e gera `figuras/`."""
    results = {}
    for case in CASES:
        with open(CACHE / f"{case}.pkl", "rb") as f:
            results[case] = pickle.load(f)

    print("\n=== TABELA: DADOS ===")
    for case, r in results.items():
        tr, cal, te = r["sizes"]
        print(f"{case}: treino={tr}, calib={cal}, teste={te}, total={tr + cal + te}, assimetria={r['skew']:.3f}")

    for case, r in results.items():
        print(f"\n=== TABELA: {case} ===")
        print(model_table(r).to_string())

    print("\n=== TABELA: DIFERENÇAS PINBALL (MSE - Quantílico, IC 95%) ===")
    for label, a, b in FAMILY_PAIRS:
        parts = []
        for case, r in results.items():
            d = _mean_pinball(r, a) - _mean_pinball(r, b)
            lo, hi = bootstrap_ci(d, r["y"].index)
            parts.append(f"{case}: {d.mean():.3f} [{lo:.3f}; {hi:.3f}]")
        print(f"{label:9s} | " + " | ".join(parts))

    print("\n=== CONTRASTES ENTRE FAMÍLIAS (efeito do modelo vs. efeito da perda, IC 95%) ===")
    between = (
        ("Linear − LightGBM · MSE", LINEAR, LGB),
        ("Linear − LightGBM · QR", QR, LQR),
        ("LightGBM − MLP · MSE", LGB, MLP),
        ("LightGBM − MLP · QR", LQR, MLPQ),
    )
    for label, a, b in between:
        parts = []
        for case, r in results.items():
            d = _mean_pinball(r, a) - _mean_pinball(r, b)
            lo, hi = bootstrap_ci(d, r["y"].index)
            parts.append(f"{case}: {d.mean():.3f} [{lo:.3f}; {hi:.3f}]")
        print(f"{label:24s} | " + " | ".join(parts))

    # Decomposição por quantil e por período do dia no ruído (LightGBM)
    noise = results["Ruído"]
    yn = noise["y"].to_numpy(float)
    err_g = yn[:, None] - noise["q"][LGB]
    err_q = yn[:, None] - noise["q"][LQR]
    pb_g = np.maximum(TAUS * err_g, (TAUS - 1.0) * err_g)
    pb_q = np.maximum(TAUS * err_q, (TAUS - 1.0) * err_q)
    print("\n=== RUÍDO: GANHO POR QUANTIL (LightGBM MSE − QR, dB) ===")
    for j in (0, 1, 4, 9, 14, 17, 18):
        print(f"  P{round(100 * TAUS[j]):02d}: MSE={pb_g[:, j].mean():.3f}, "
              f"QR={pb_q[:, j].mean():.3f}, dif={(pb_g[:, j] - pb_q[:, j]).mean():+.3f}")

    hours = noise["y"].index.hour
    periods = (
        ("Noite (00--06h)", (hours <= 6)),
        ("Dia (07--19h)", (hours >= 7) & (hours <= 19)),
        ("Serão (20--23h)", (hours >= 20)),
    )
    print("\n=== RUÍDO: GANHO POR PERÍODO DO DIA (LightGBM MSE − QR, dB) ===")
    for name, mask in periods:
        d = pb_g[mask].mean(axis=1) - pb_q[mask].mean(axis=1)
        res_skew = float(pd.Series(err_q[mask, P50]).skew())
        print(f"  {name:16s} (n={int(mask.sum()):5d}): MSE={pb_g[mask].mean():.3f}, "
              f"QR={pb_q[mask].mean():.3f}, dif={d.mean():+.3f}, skew_res={res_skew:+.2f}")

    # Tabela de planeamento nas urgências (mesmos dados de urgencias_custo.png)
    urg = results["Urgências"]
    yu = urg["y"].to_numpy(float)
    print("\n=== TABELA: URGÊNCIAS (custo de planeamento, sobra=1) ===")
    for ratio in (1, 2, 3, 5, 9):
        j = int(np.argmin(np.abs(TAUS - ratio / (ratio + 1.0))))
        g = purchase_cost(yu, urg["q"][LGB][:, j], ratio, surplus=1.0)
        q = purchase_cost(yu, urg["q"][LQR][:, j], ratio, surplus=1.0)
        m = purchase_cost(yu, urg["q"][MULTI][:, j], ratio, surplus=1.0)
        lo, hi = bootstrap_ci(g - q, urg["y"].index)
        print(f"  r={ratio}:1 (P{round(100 * TAUS[j]):02d}) | LGB_MSE={g.mean():.0f} | "
              f"LGB_QR={q.mean():.0f} (dif={g.mean() - q.mean():+.0f} [{lo:+.0f}; {hi:+.0f}]) | "
              f"CB_Multi={m.mean():.0f}")

    load = results["Carga"]
    y = load["y"].to_numpy(float)
    print("\n=== TABELA: RESERVA (Carga) ===")
    res_rows = []
    for model in MODEL_ORDER:
        vals = np.mean([
            [(load["q"][k][:, P90] - load["q"][k][:, P50]).mean(),
             100.0 * (y > load["q"][k][:, P90]).mean(),
             reserve_cost(y, load["q"][k]).mean()]
            for k in _keys(load, model)
        ], axis=0)
        res_rows.append((model, *vals))
    print(pd.DataFrame(res_rows, columns=["Modelo", "Reserva_MW", "Acima_P90_pct", "EUR_h"])
          .sort_values("EUR_h").to_string(index=False))

    print("\n=== TABELA: SIGMA ROBUSTO (LightGBM, σ(x) ajustado a (y−μ)² ou a |y−μ|) ===")
    for case, result in results.items():
        cells = []
        for model in (LGB, LGB_MAE, LQR):
            s = interval_scores(result["y"], result["q"][model])
            cells.append(f"{model}: {s['pinball']:.3f} / {s['winkler']:.2f}")
        print(f"  {case:9s} | " + " | ".join(cells))

    print("\n=== TABELA: COMPRA (Carga, LightGBM) ===")
    print(plot_compra(load).round(1).to_string())
    plot_ruido(results["Ruído"])
    plot_urgencias(results["Urgências"])
    print(f"\nFiguras guardadas em {FIGURES}/")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--figuras" not in args:
        for case in (args or CASES):
            train_case(case, n_jobs=1)
    if not args or "--figuras" in args:
        report_outputs()
