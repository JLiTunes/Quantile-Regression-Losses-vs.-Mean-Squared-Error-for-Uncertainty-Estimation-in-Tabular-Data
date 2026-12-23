"""Figuras do notebook e tabelas LaTeX produzidas a partir das mesmas previsões."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark import LGB, LQR, MULTI, QR
from comparison import capacity, contrasts, costs, staffing, summary
from metrics import P10, P50, P90, coverage_tests, crps, reserve

OUT = Path(__file__).resolve().parents[1] / "report" / "generated"
TEAL, NAVY, ORANGE = "#00796E", "#183652", "#C55223"


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ax in fig.axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=NAVY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.show()


def diagnostics(carga, ruido):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.45), layout="constrained")
    for ax, r, title in zip(axes, (carga, ruido), ("Carga", "Ruído")):
        ax.axvline(80, ls="--", lw=1, color=NAVY)
        coverage = [summary(r, cal)["PICP (%)"] for cal in (False, True)]
        for i, model in enumerate([LGB, LQR, MULTI]):
            before, after = [series[model] for series in coverage]
            ax.plot([before, after], [i, i], color="#AABDC7", lw=2)
            ax.scatter(before, i, facecolors="white", edgecolors=ORANGE, s=52,
                       label="Inicial" if i == 0 else None, zorder=3)
            ax.scatter(after, i, color=TEAL, s=25, label="Calibrada" if i == 0 else None, zorder=4)
        ax.set(yticks=[0, 1, 2], yticklabels=["LightGBM σ(x)", "LightGBM QR", "CatBoost Multi"],
               xlabel="Cobertura de P10–P90 (%)", ylim=(-.55, 2.6))
        ax.set_title(title, loc="left", color=NAVY)
        ax.legend(loc="lower center", bbox_to_anchor=(.63, 1), frameon=False, ncol=2, fontsize=8)
    save(fig, "calibracao")


def week(result):
    y = result.y
    start = y.index.get_loc("2026-01-05 00:00")
    sl = slice(start, start + 168)
    q = result.calibrated[LQR][sl]
    fig, ax = plt.subplots(figsize=(9, 2.65), layout="constrained")
    x = np.arange(len(q))
    ax.fill_between(x, q[:, P10], q[:, P90], color=TEAL, alpha=.19, label="P10–P90")
    ax.plot(x, q[:, P50], lw=1.5, color=TEAL, label="Mediana")
    ax.plot(x, y.iloc[sl], lw=1.25, color=NAVY, label="Carga observada")
    ax.set(ylabel="MW", xticks=np.arange(12, 168, 24), xlim=(0, 167),
           xticklabels=["Seg 5", "Ter 6", "Qua 7", "Qui 8", "Sex 9", "Sáb 10", "Dom 11"])
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9)
    save(fig, "carga")


def rents(result):
    q = result.calibrated[QR]
    order = q[:, P50].argsort()
    y, q = result.y.to_numpy()[order], q[order]
    x = np.arange(1, len(y)+1)
    fig, ax = plt.subplots(figsize=(9, 2.65), layout="constrained")
    ax.vlines(x, q[:, P10], q[:, P90], color=TEAL, alpha=.55, lw=2.6, label="P10–P90")
    ax.scatter(x, q[:, P50], color=NAVY, s=12, label="Mediana")
    ax.scatter(x, y, color=ORANGE, s=16, marker="x", label="Renda observada")
    ax.set(xlabel="Geografias ordenadas pela mediana prevista", ylabel="€/m²", xlim=(0, len(y)+1))
    ax.legend(ncol=3, loc="upper left", frameon=False, fontsize=9)
    save(fig, "rendas")


def noise(result):
    y = result.y
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.85), layout="constrained")
    for model, color in [(LGB, ORANGE), (LQR, TEAL)]:
        q = result.calibrated[model]
        within = (y >= q[:, P10]) & (y <= q[:, P90])
        for ax, values in zip(axes, [crps(y, q), 100 * within.to_numpy()]):
            hourly = pd.Series(values).groupby(y.index.hour).mean()
            ax.plot(hourly, color=color, label=model, lw=1.6, marker=".", ms=5)
            ax.set(xticks=[0, 4, 8, 12, 16, 20, 23], xlabel="Hora do registo", xlim=(0, 23))
    axes[0].set_ylabel("CRPS (dB)")
    axes[1].set_ylabel("Cobertura (%)")
    axes[1].axhline(80, color=NAVY, lw=1, ls="--")
    axes[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9)
    save(fig, "ruido")


def emergencies(result):
    cost = staffing(result)
    fig, ax = plt.subplots(figsize=(9, 2.65), layout="constrained")
    x = np.arange(len(cost))
    ax.axhline(0, color=TEAL, lw=1.6, label="LightGBM QR")
    ax.fill_between(x, 100 * cost["IC inf."] / cost.QR, 100 * cost["IC sup."] / cost.QR,
                    color=ORANGE, alpha=.15)
    ax.plot(x, 100 * (cost["Gauss."] / cost.QR - 1), color=ORANGE, lw=1.6, marker=".", ms=6,
            label="LightGBM σ(x)")
    ax.plot(x, 100 * (cost.Multi / cost.QR - 1), color=NAVY, lw=1.6, marker=".", ms=6,
            label="CatBoost Multi")
    ax.set(xticks=x, xticklabels=[f"{r}:1 ({n})" for r, n in zip(cost.index, cost["Nível"])],
           xlabel="Custo de faltar face a sobrar (quantil escalado)",
           ylabel="Custo face à QR (%)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9)
    save(fig, "urgencias")


def table(filename, df, precision):
    """Gera apenas o corpo. Cabeçalhos e unidades pertencem ao relatório."""
    def format_value(x, n):
        if isinstance(x, str):
            return x.replace("σ", r"$\sigma$").replace("−", "$-$")
        return f"{x:,.{n}f}".replace(",", r"\,").replace(".", ",")
    lines = []
    for key, row in df.iterrows():
        values = [format_value(str(key), 0)]
        values += [format_value(x, n) for x, n in zip(row, precision, strict=True)]
        lines.append(" & ".join(values) + r" \\")
    (OUT / f"{filename}.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def export_report(results):
    OUT.mkdir(exist_ok=True)
    for case, name, digits in [("Carga", "carga", 2), ("Rendas", "rendas", 3), ("Ruído", "ruido", 3), ("Urgências", "urgencias", 0)]:
        r = results[case]
        table(name, summary(r), [digits, 1, 2, 2])
        if case != "Rendas":
            table(name + "-ic", contrasts(r), [digits] * 3)
    load = results["Carga"]
    table("reserva", capacity(load), [1, 1, 0])
    table("compra", costs(load), [0, 0, 0, 0, 0, 0])
    table("reserva-ic", contrasts(load, reserve).iloc[:2], [0] * 3)
    coef = load.coefficients.loc[["feriado", "fim_de_semana"], ["MSE", .1, .5, .9]]
    table("efeitos", coef.set_axis(["Feriado", "Fim de semana"]), [1] * 4)
    tests = np.array([coverage_tests(load.y, q) for q in load.calibrated.values()])
    mantissa, exponent = f"{tests.max():.1e}".split("e")
    max_p = mantissa.replace(".", "{,}") + rf"\times 10^{{{int(exponent)}}}"
    (OUT / "testes.tex").write_text(max_p, encoding="utf-8")
    week(load)
    rents(results["Rendas"])
    noise(results["Ruído"])
    table("escala", staffing(results["Urgências"]), [0, 0, 0, 0, 0, 0])
    emergencies(results["Urgências"])
