"""Comparações emparelhadas e decisões aplicadas à carga elétrica."""
import numpy as np
import pandas as pd

from benchmark import LGB, LQR, LINEAR, MULTI, QR
from metrics import TAUS, P50, P90, bootstrap, crps, purchase, reserve, scores


def summary(result, calibrated=True):
    predictions = result.calibrated if calibrated else result.raw
    return pd.DataFrame({name: scores(result.y, q) for name, q in predictions.items()}).T.sort_values("CRPS")


def contrasts(result, metric=crps):
    values = {m: metric(result.y.to_numpy(), q) for m, q in result.calibrated.items()}
    rows = {}
    for label, a, b in [("MSE − QR · linear", LINEAR, QR), ("MSE − QR · LightGBM", LGB, LQR),
                        ("Linear − LightGBM · MSE", LINEAR, LGB), ("Linear − LightGBM · QR", QR, LQR)]:
        diff = values[a] - values[b]
        rows[label] = [diff.mean(), *bootstrap(diff, result.y.index)]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["Diferença", "IC inf.", "IC sup."])


def capacity(result):
    y = result.y.to_numpy()
    rows = {name: [(q[:, P90] - q[:, P50]).mean(), 100 * (y > q[:, P90]).mean(),
                   reserve(y, q).mean()] for name, q in result.calibrated.items()}
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=["Reserva (MW)", "Acima de P90 (%)", "€/h"]).sort_values("€/h")


def costs(result):
    y = result.y.to_numpy()
    # O P50 gaussiano antes da calibração é a média prevista pelo LightGBM.
    mean = result.raw[LGB][:, P50]
    rows = []
    for price in (30, 50, 100, 200, 300, 500, 1000):
        j = np.argmin(abs(TAUS - price / (price + 10)))
        g, q = [purchase(y, result.calibrated[m][:, j], price) for m in (LGB, LQR)]
        rows.append([price, f"P{round(100*TAUS[j])}", purchase(y, mean, price).mean(),
                     g.mean(), q.mean(), *bootstrap(g - q, result.y.index)])
    return pd.DataFrame(rows, columns=["Falta", "Nível", "Média", "Gauss.", "QR",
                                      "IC inf.", "IC sup."]).set_index("Falta")


def staffing(result):
    """Custo de escalar a urgência para um quantil, com a sobra a valer 1 por atendimento."""
    y = result.y.to_numpy()
    rows = []
    for ratio in (1, 2, 3, 5, 9):
        j = np.argmin(abs(TAUS - ratio / (ratio + 1)))
        g, q, m = [purchase(y, result.calibrated[name][:, j], ratio, surplus=1)
                   for name in (LGB, LQR, MULTI)]
        rows.append([ratio, f"P{round(100*TAUS[j])}", g.mean(), q.mean(), m.mean(),
                     *bootstrap(g - q, result.y.index)])
    return pd.DataFrame(rows, columns=["Falta/sobra", "Nível", "Gauss.", "QR", "Multi",
                                       "IC inf.", "IC sup."]).set_index("Falta/sobra")