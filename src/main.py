"""Registo de modelos e datasets, e a execucao dos casos de estudo.

O projeto tem duas partes. Os dois casos de estudo em Portugal (E-REDES e INE) usam os
modelos do relatorio. Os datasets e modelos antigos (ruido e habitacao do Porto, e
sintetico) continuam a correr, para comparar com a versao anterior do trabalho.

Uso:
    python main.py            # os dois casos de estudo e os efeitos por quantil
    python main.py energia    # so a carga eletrica
    python main.py porto      # so as rendas
    python main.py efeitos    # so a tabela de efeitos por quantil
    python main.py 1          # um dataset antigo (1 Porto, 2 ruido, 3 sintetico)
    python main.py menu       # menu interativo dos datasets e modelos antigos
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

# o proprio diretorio tem de estar no path, para o script correr da raiz
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import metrics
from data import LOADERS, PASTA, split, split_temporal
from metrics import crps_from_quantiles, mean_width, picp, pinball_loss
from dummy import fit_dummy
from gbm import (
    fit_catboost_multiquantile,
    fit_catboost_quantile,
    fit_lgbm_gaussian,
    fit_lgbm_hetero,
    fit_lgbm_hetero_pt,
    fit_lgbm_quantile,
    fit_lgbm_quantile_pt,
)
from mse import (
    fit_gaussian_global,
    fit_gaussian_global_pt,
    fit_gaussian_hetero,
    fit_gaussian_hetero_pt,
)
from quant_reg import TAUS, fit_linear_qr_all, fit_linear_qr_highs

warnings.filterwarnings("ignore")
SEED = 0
NOMES_Q = [f"q{int(t * 100):02d}" for t in TAUS]

# Registo de modelos. Cada modelo e uma funcao de ajuste com uma destas assinaturas:
#   fit(X_train, y_train, X_test, taus)               -> (n_test, n_taus)
#   fit(X_train, y_train, X_val, y_val, X_test, taus) -> (n_test, n_taus)
# Um modelo novo entra aqui e aparece na tabela de resultados.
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

DATASETS = {
    "1": {"name": "Habitação no Porto", "loader": LOADERS["porto_housing"], "temporal": True},
    "2": {"name": "Ruído urbano no Porto", "loader": LOADERS["porto_noise"], "temporal": True},
    "3": {"name": "Synthetic heteroscedastic", "loader": LOADERS["synthetic"], "temporal": False},
}


def chave_modelo(nome: str) -> str:
    """Nome de modelo seguro para nome de ficheiro (sem espacos nem parenteses)."""
    return "".join(c if c.isalnum() else "_" for c in nome)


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


# --------------------------------------------------------------------------- #
# modelos e datasets dos dois casos de estudo
# --------------------------------------------------------------------------- #
# Os nomes sao os que aparecem nas tabelas e nos ficheiros de `data/`.
MODELS_PT = {
    "1": {"name": "Dummy (quantis do treino)", "fit": fit_dummy, "needs_val": False},
    "2": {"name": "MSE + sigma global", "fit": fit_gaussian_global_pt, "needs_val": False},
    "3": {"name": "MSE + sigma(x)", "fit": fit_gaussian_hetero_pt, "needs_val": False},
    "4": {"name": "QR linear", "fit": fit_linear_qr_highs, "needs_val": False},
    "5": {"name": "LightGBM quantile", "fit": fit_lgbm_quantile_pt, "needs_val": False},
    "6": {"name": "LightGBM MSE sigma(x)", "fit": fit_lgbm_hetero_pt, "needs_val": False},
    "7": {"name": "CatBoost MultiQuantile", "fit": fit_catboost_multiquantile, "needs_val": False},
    "8": {"name": "CatBoost Quantile (por tau)", "fit": fit_catboost_quantile, "needs_val": False},
}

# Os dois casos de estudo. O corte e sempre temporal: o teste fica no fim.
DATASETS_PT = {
    "energia": {
        "name": "Carga eletrica nacional (E-REDES)",
        "loader": LOADERS["carga"],
        "temporal": True,
    },
    "porto": {
        "name": "Rendas no Porto (INE)",
        "loader": LOADERS["rendas"],
        "temporal": True,
    },
}


def fit_and_predict_pt(model, train, val, test, taus=TAUS):
    """Treina uma vez e preve a calibracao e o teste em conjunto.

    Devolve (n_cal, n_taus) e (n_teste, n_taus). Prever os dois blocos com o mesmo
    modelo evita treinar duas vezes e mantem a calibracao comparavel com o teste.
    """
    X_train, y_train = train
    X_val, y_val = val
    X_test, _ = test
    X_futuro = pd.concat([X_val, X_test])   # uma so previsao para a calibracao e o teste

    if model["needs_val"]:
        Q = model["fit"](X_train, y_train, X_val, y_val, X_futuro, taus)
    else:
        Q = model["fit"](X_train, y_train, X_futuro, taus)

    Q = np.asarray(Q, dtype=float).reshape(len(X_val) + len(X_test), -1)
    return Q[: len(X_val)], Q[len(X_val):]


def evaluate_pt(y_true, preds, taus=TAUS):
    """Score de uma matriz (n_teste, n_taus) com todas as metricas partilhadas."""
    return metrics.avaliar(y_true, preds, taus)


def _guardar(caso, resumo, previsoes, meta_teste):
    """Grava o resumo, o teste e uma tabela de previsoes por modelo em `data/`."""
    resumo.to_csv(PASTA / f"resumo_{caso}.csv", index=False)
    if meta_teste is None:
        base = pd.DataFrame(index=range(len(next(iter(previsoes.values())))))
    elif caso == "energia":
        base = pd.DataFrame(
            {"instante": meta_teste["instante"].to_numpy(), "real": meta_teste["mw"].to_numpy()}
        )
        base.to_csv(PASTA / f"real_{caso}.csv", index=False)
    else:
        base = meta_teste.copy()
        base.to_csv(PASTA / f"real_{caso}.csv", index=False)

    for nome, Q in previsoes.items():
        tabela = base.copy() if caso == "porto" else pd.DataFrame(index=range(len(Q)))
        tabela[NOMES_Q] = Q
        tabela.to_csv(PASTA / f"prev_{caso}_{chave_modelo(nome)}.csv", index=False)


def correr(caso, salvar=True, taus=TAUS):
    """Corre todos os modelos de um caso e compara com e sem calibracao."""
    if caso in DATASETS_PT:
        ds, modelos = DATASETS_PT[caso], MODELS_PT
    elif caso in DATASETS:
        ds, modelos = DATASETS[caso], MODELS
    else:
        raise ValueError(f"caso desconhecido: {caso}")

    X, y, meta = ds["loader"]()
    if caso in DATASETS_PT:
        train, val, test = split_temporal(X, y, meta, seed=SEED)
    else:
        train, val, test = split(X, y, temporal=ds["temporal"], seed=SEED)

    X_cal, y_cal = val
    _, y_teste = test

    print(f"\n=== {ds['name']} ===")
    print(f"treino: {len(train[0])} | calibracao: {len(X_cal)} | teste: {len(y_teste)}")

    resumo, previsoes = [], {}
    for entrada in modelos.values():
        inicio = time.perf_counter()
        try:
            Q_cal, Q_teste = fit_and_predict_pt(entrada, train, val, test, taus)
        except Exception as erro:  # um modelo que falha nao deve parar o resto
            print(f"   {entrada['name']:30s} falhou: {type(erro).__name__}: {erro}")
            continue
        duracao = time.perf_counter() - inicio

        deslocamento = metrics.deltas_calibracao(y_cal, Q_cal, taus)
        versoes = [
            ("", Q_teste),
            (" (calibrado)", metrics.aplicar_calibracao(Q_teste, deslocamento)),
        ]
        for rotulo, previsao in versoes:
            previsoes[entrada["name"] + rotulo] = previsao
            linha = {"modelo": entrada["name"] + rotulo, **evaluate_pt(y_teste, previsao, taus)}
            linha["segundos"] = round(duracao, 1)
            resumo.append(linha)
            print(
                f"   {entrada['name'] + rotulo:44s} pinball={linha['pinball']:7.2f}  "
                f"cobertura80={linha['cobertura_80']:.3f}  "
                f"largura80={linha['largura_80']:7.2f}  {duracao:5.1f}s"
            )

    resumo = pd.DataFrame(resumo).sort_values("pinball").reset_index(drop=True)
    if salvar:
        meta_teste = None if meta is None else meta.loc[test[1].index].reset_index(drop=True)
        _guardar(caso, resumo, previsoes, meta_teste)
    return resumo, previsoes


# --------------------------------------------------------------------------- #
# efeitos por quantil (a pergunta que so a regressao quantilica responde)
# --------------------------------------------------------------------------- #
TAUS_EFEITOS = (0.10, 0.50, 0.90)
VARIAVEIS_EFEITO = ["feriado", "fim_de_semana", "hora", "mw_lag24"]


def _coeficientes(X, y):
    """Coeficientes da media (MSE) e de tres quantis, nas variaveis escolhidas."""
    from sklearn.linear_model import LinearRegression, QuantileRegressor

    A = pd.get_dummies(X, drop_first=True, dtype=float)
    colunas = {"MSE": LinearRegression().fit(A, y).coef_}
    for tau in TAUS_EFEITOS:
        ajuste = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(A, y)
        colunas[f"P{int(tau * 100):02d}"] = ajuste.coef_
    return pd.DataFrame(colunas, index=A.columns).loc[VARIAVEIS_EFEITO].round(1)


def efeitos_quantis(salvar=True, max_linhas=6000):
    """Efeito de cada variavel em cada quantil da carga.

    A media (MSE) da um so numero por variavel. A regressao quantilica da um numero
    por quantil, e e isso que mostra onde o risco esta: num feriado a carga minima
    desce muito mais do que o pico.

    O ajuste repete-se nas duas metades da amostra, para se ver se o sinal depende
    do periodo e nao de um ano em particular.
    """
    print("\n=== Efeitos por quantil (carga eletrica) ===")
    X, y, meta = LOADERS["carga"]()
    treino, calibracao, _ = split_temporal(X, y, meta, seed=SEED)
    # a leitura usa as horas antes do teste, as mais recentes primeiro
    X = pd.concat([treino[0], calibracao[0]]).iloc[-max_linhas:]
    y = np.concatenate([np.asarray(treino[1]), np.asarray(calibracao[1])])[-max_linhas:]
    meio = len(X) // 2

    amostras = {
        "completa": (X, y),
        "1.\u00aa metade": (X.iloc[:meio], y[:meio]),
        "2.\u00aa metade": (X.iloc[meio:], y[meio:]),
    }

    tabelas = []
    for nome, (X_am, y_am) in amostras.items():
        print(f"   ajuste: {nome}")
        tabela = _coeficientes(X_am, y_am)
        tabela["amostra"] = nome
        tabelas.append(tabela)

    efeitos = pd.concat(tabelas).reset_index(names="variavel")
    efeitos = efeitos[["amostra", "variavel", "MSE", "P10", "P50", "P90"]]
    print(efeitos.to_string(index=False))
    if salvar:
        efeitos.to_csv(PASTA / "efeitos_energia.csv", index=False)
    return efeitos


def menu_original():
    """Menu interativo dos datasets e modelos antigos."""
    todos = str(len(DATASETS) + 1)
    print("Datasets:")
    for key, dataset in DATASETS.items():
        print(f"{key}. {dataset['name']}")
    print(f"{todos}. All datasets")

    dataset_choice = input(f"Choose 1-{todos}: ").strip()
    if dataset_choice == todos:
        dataset_keys = list(DATASETS)
    elif dataset_choice in DATASETS:
        dataset_keys = [dataset_choice]
    else:
        raise ValueError(f"Please choose 1 to {todos}.")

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


def main():
    escolha = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if escolha == "menu":
        menu_original()
        return
    if escolha in ("tudo", "energia"):
        correr("energia")
    if escolha in ("tudo", "porto"):
        correr("porto")
    if escolha in ("tudo", "efeitos"):
        efeitos_quantis()
    if escolha in DATASETS:
        correr(escolha)   # os datasets originais continuam a correr


if __name__ == "__main__":
    main()
