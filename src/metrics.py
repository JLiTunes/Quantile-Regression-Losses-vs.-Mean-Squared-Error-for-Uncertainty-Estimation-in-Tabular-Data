import numpy as np

# file that defines metrics like pinball loss so we have a consistent meaning for all models

def pinball_loss(y, q, tau): 
    d = np.asarray(y) - np.asarray(q)
    return np.mean(np.maximum(tau * d, (tau - 1) * d))

def picp(y, lower, upper): #prediction interval coverage probability - answers whether the interval contains the truth as often as it promises:
    y = np.asarray(y)
    return np.mean((y >= lower) & (y <= upper))

def mean_width(lower, upper): #just mean interval width, not a loss function, but useful for comparing models
    return np.mean(upper - lower)

def crps_from_quantiles(y, preds, taus): #standard metric for evaluating a full predicted probability distribution
    return np.mean([pinball_loss(y, preds[:, i], t) for i, t in enumerate(taus)])
# --------------------------------------------------------------------------- #
# Extras usados nos dois casos de estudo
# --------------------------------------------------------------------------- #
# Mantem as quatro metricas de cima e acrescenta o interval score, a calibracao por
# quantil e as verificacoes de ordem dos quantis.

import numpy as np


def pinball(y, Q, taus):
    """Pinball de cada quantil, pela ordem de `taus`."""
    y = np.asarray(y, dtype=float)[:, None]
    Q = np.asarray(Q, dtype=float)
    taus = np.asarray(taus, dtype=float)[None, :]
    d = y - Q
    return np.maximum(taus * d, (taus - 1) * d).mean(axis=0)


def crps_duplo(y, Q, taus):
    """CRPS na escala usual: o dobro da media das pinball losses."""
    return float(2.0 * pinball(y, Q, taus).mean())


def interval_score(y, inferior, superior, alpha=0.2):
    """Interval score de Winkler: pune bandas largas E falhas de cobertura."""
    y = np.asarray(y, dtype=float)
    lo = np.asarray(inferior, dtype=float)
    hi = np.asarray(superior, dtype=float)
    return float(
        np.mean(
            (hi - lo)
            + (2.0 / alpha) * np.maximum(lo - y, 0.0)
            + (2.0 / alpha) * np.maximum(y - hi, 0.0)
        )
    )


def quantile_crossing_rate(Q):
    """Fracao de linhas com pelo menos um quantil fora de ordem."""
    Q = np.asarray(Q, dtype=float)
    return float((np.diff(Q, axis=1) < 0).any(axis=1).mean())


def asymmetry_index(Q):
    """Razao entre a cauda de cima e a de baixo, na mediana. 1 e simetrico."""
    Q = np.asarray(Q, dtype=float)
    meio = Q.shape[1] // 2
    cima = np.maximum(Q[:, -1] - Q[:, meio], 0.0)
    baixo = np.maximum(Q[:, meio] - Q[:, 0], 1e-6)
    return float(np.median(cima / baixo))


def crossings(Q):
    """Numero de pares de quantis fora de ordem."""
    return int((np.diff(np.asarray(Q, dtype=float), axis=1) < 0).sum())


def garantir_ordem(Q):
    """Torna cada linha crescente, sem trocar de coluna."""
    return np.maximum.accumulate(np.asarray(Q, dtype=float), axis=1)


# --------------------------------------------------------------------------- #
# calibracao por quantil (a versao multi-quantil da CQR de Romano et al., 2019)
# --------------------------------------------------------------------------- #
def deltas_calibracao(y_val, Q_val, taus):
    """Deslocamento por quantil, medido onde o modelo nao foi treinado.

    Se as previsoes forem demasiado baixas, o residuo e positivo e o quantil sobe.
    """
    y_val = np.asarray(y_val, dtype=float)
    Q_val = np.asarray(Q_val, dtype=float)
    return np.array([np.quantile(y_val - Q_val[:, i], tau) for i, tau in enumerate(taus)])


def aplicar_calibracao(Q, deltas):
    """Soma o deslocamento a cada coluna e volta a impor a ordem."""
    return garantir_ordem(np.asarray(Q, dtype=float) + np.asarray(deltas, dtype=float)[None, :])


# --------------------------------------------------------------------------- #
# resumo
# --------------------------------------------------------------------------- #
def avaliar(y, Q, taus, nivel=0.8):
    """Resumo das metricas para o intervalo central de nivel `nivel`."""
    Q = np.asarray(Q, dtype=float)
    taus = np.asarray(taus, dtype=float)
    i_lo = int(np.argmin(np.abs(taus - (1 - nivel) / 2)))
    i_hi = int(np.argmin(np.abs(taus - (1 + nivel) / 2)))

    return {
        "pinball": float(pinball(y, Q, taus).mean()),
        "crps": crps_duplo(y, Q, taus),
        f"cobertura_{int(nivel * 100)}": picp(y, Q[:, i_lo], Q[:, i_hi]),
        f"largura_{int(nivel * 100)}": mean_width(Q[:, i_lo], Q[:, i_hi]),
        f"winkler_{int(nivel * 100)}": interval_score(y, Q[:, i_lo], Q[:, i_hi], alpha=1 - nivel),
        "cruzamentos": crossings(Q),
        "assimetria": asymmetry_index(Q),
    }


def calibration(y, predictions):
    """Empirical fraction at or below each predicted quantile."""
    return (np.asarray(y)[:, None] <= predictions).mean(axis=0)
