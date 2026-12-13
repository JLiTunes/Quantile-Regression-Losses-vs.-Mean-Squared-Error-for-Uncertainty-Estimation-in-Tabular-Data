"""Analise dos casos de estudo: tabelas, graficos e custos (E-REDES e INE).

Le as tabelas que o `main.py` guarda em `data/` e produz as figuras em `figuras/`.
Nao treina modelos, por isso o notebook abre depressa.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)

# --------------------------------------------------------------------------- #
# Tabelas, graficos e custos dos casos de estudo (E-REDES e INE)
# --------------------------------------------------------------------------- #
from pathlib import Path

import metrics
from main import chave_modelo

RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "figuras"
FIGURAS.mkdir(exist_ok=True)

CORES = {"real": "#1f1f1f", "banda": "#2b6cb0", "destaque": "#c53030"}


# --------------------------------------------------------------------------- #
# auxiliares
# --------------------------------------------------------------------------- #
def _perto(taus, valor: float) -> int:
    """Indice do quantil mais proximo de `valor` (0.10 -> coluna do P10)."""
    return int(np.argmin(np.abs(np.asarray(taus, dtype=float) - valor)))


def _instantes(valores) -> pd.Series:
    """Converte instantes para datetime, aceitando a mistura de +00:00 e +01:00
    que o fuso de Lisboa produz ao longo do ano."""
    return pd.to_datetime(pd.Series(valores), utc=True, format="mixed")


def hora_do_dia(valores) -> pd.Series:
    """Hora local de cada instante (0-23)."""
    return _instantes(valores).dt.tz_convert("Europe/Lisbon").dt.hour


def _guardar(fig, nome: str) -> Path:
    caminho = FIGURAS / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=140)
    plt.close(fig)   # sem isto o Jupyter mostra a figura outra vez no fim da celula
    return caminho


def tabela(resumo: pd.DataFrame, titulo: str = "") -> pd.DataFrame:
    """Tabela pronta a mostrar: metricas arredondadas e ordenadas por pinball."""
    colunas = ["modelo", "pinball", "crps", "cobertura_80", "largura_80", "winkler_80", "segundos"]
    tabela = resumo[[c for c in colunas if c in resumo]].copy()
    for coluna in ["pinball", "crps", "largura_80", "winkler_80"]:
        if coluna in tabela:
            tabela[coluna] = tabela[coluna].round(2)
    if "cobertura_80" in tabela:
        tabela["cobertura_80"] = tabela["cobertura_80"].round(3)
    if titulo:
        print(titulo)
    return tabela


# --------------------------------------------------------------------------- #
# energia
# --------------------------------------------------------------------------- #
def grafico_bandas(instante, y, Q, taus, modelo: str, dias: int = 7, nome: str | None = None):
    """Uma semana de previsao: banda de 80%, mediana e valor real."""
    instante = _instantes(instante).dt.tz_convert("Europe/Lisbon")
    lo, med, hi = _perto(taus, 0.10), _perto(taus, 0.50), _perto(taus, 0.90)
    n = min(len(y), dias * 24)

    fig, eixo = plt.subplots(figsize=(11, 4))
    eixo.fill_between(instante[:n], Q[:n, lo], Q[:n, hi], color=CORES["banda"], alpha=0.25, label="banda 80%")
    eixo.plot(instante[:n], Q[:n, med], color=CORES["banda"], lw=1.8, label="mediana prevista")
    eixo.plot(instante[:n], np.asarray(y)[:n], color=CORES["real"], lw=1.2, label="carga real")
    eixo.set_title(f"Carga horaria: previsao e banda de 80% ({modelo})")
    eixo.set_ylabel("MW")
    eixo.legend(loc="upper left", fontsize=8)
    eixo.tick_params(axis="x", labelsize=8)
    fig.autofmt_xdate()
    return _guardar(fig, nome or "energia_bandas.png")


def grafico_calibracao(y, Q, taus, modelo: str, nome: str = "energia_calibracao.png"):
    """Cobertura e pinball por quantil: onde e que o modelo erra mais."""
    taus = np.asarray(taus, dtype=float)
    y = np.asarray(y, dtype=float)

    cobertura_baixo = np.array([np.mean(y <= Q[:, i]) for i in range(len(taus))])
    perdas = metrics.pinball(y, Q, taus)

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    eixos[0].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    eixos[0].plot(taus, cobertura_baixo, "o-", color=CORES["banda"], label=modelo)
    eixos[0].set_xlabel("quantil pedido")
    eixos[0].set_ylabel("fracao de valores abaixo")
    eixos[0].set_title("Calibracao")
    eixos[0].legend(fontsize=8)

    eixos[1].bar(taus, perdas, width=0.035, color=CORES["banda"])
    eixos[1].set_xlabel("quantil")
    eixos[1].set_ylabel("pinball loss")
    eixos[1].set_title("Perda por quantil")
    return _guardar(fig, nome)


def grafico_cobertura_hora(teste: pd.DataFrame, y, Q, taus, nome: str = "energia_cobertura_hora.png"):
    """Cobertura do intervalo de 80% em cada hora do dia.

    Mostra se a banda falha sistematicamente numa parte do dia (por exemplo no
    pico da tarde), o que uma metrica global esconde.
    """
    dentro = (np.asarray(y) >= Q[:, _perto(taus, 0.10)]) & (np.asarray(y) <= Q[:, _perto(taus, 0.90)])
    por_hora = pd.DataFrame({"hora": teste["hora"].to_numpy(), "dentro": dentro}).groupby("hora")["dentro"].mean()

    fig, eixo = plt.subplots(figsize=(8, 3.5))
    eixo.bar(por_hora.index, por_hora.to_numpy(), color=CORES["banda"])
    eixo.axhline(0.8, color=CORES["destaque"], ls="--", lw=1.2, label="nominal 80%")
    eixo.set_xlabel("hora do dia")
    eixo.set_ylabel("cobertura")
    eixo.set_title("Cobertura da banda de 80% por hora")
    eixo.set_ylim(0.5, 1.0)
    eixo.legend(fontsize=8)
    return _guardar(fig, nome)


# --------------------------------------------------------------------------- #
# porto
# --------------------------------------------------------------------------- #
def grafico_porto(teste: pd.DataFrame, y, Q, taus, modelo: str, nome: str = "porto_intervalos.png"):
    """Renda real contra a banda prevista, por freguesia."""
    lo, med, hi = _perto(taus, 0.10), _perto(taus, 0.50), _perto(taus, 0.90)
    ordem = np.argsort(np.asarray(y))
    posicoes = np.arange(len(ordem))

    fig, eixo = plt.subplots(figsize=(11, 4.5))
    eixo.vlines(posicoes, Q[ordem, lo], Q[ordem, hi], color=CORES["banda"], alpha=0.5, lw=3, label="banda 80%")
    eixo.plot(posicoes, Q[ordem, med], "o", ms=3, color=CORES["banda"], label="mediana prevista")
    eixo.plot(posicoes, np.asarray(y)[ordem], "x", ms=5, color=CORES["real"], label="renda real")

    nomes = teste["geo"].to_numpy()[ordem]
    passo = max(1, len(posicoes) // 14)
    eixo.set_xticks(posicoes[::passo])
    eixo.set_xticklabels([n[:14] for n in nomes[::passo]], rotation=60, ha="right", fontsize=7)
    eixo.set_ylabel("EUR/m2")
    eixo.set_title(f"Renda de novos contratos: banda prevista e valor real ({modelo})")
    eixo.legend(fontsize=8)
    return _guardar(fig, nome)


# --------------------------------------------------------------------------- #
# leitura de resultados guardados
# --------------------------------------------------------------------------- #
def custo_reserva(real, previsoes, taus, preco_reserva: float = 10.0, preco_falta: float = 300.0) -> pd.DataFrame:
    """Compara modelos pelo custo de garantir fornecimento com o quantil 90%.

    Regra de decisao: reserva-se `Q90 - Q50` acima da mediana em cada hora. Se a
    carga real passar o Q90, paga-se energia nao servida.

    `preco_reserva` (EUR/MWh reservado) e `preco_falta` (EUR/MWh em falta) sao valores
    de ordem de grandeza, para ilustrar o raciocinio; o custo da energia nao
    servida e muito superior ao da reserva, e e isso que pune as bandas que
    falham. Mudando os precos muda o modelo escolhido, o que tambem e uma
    conclusao: a decisao depende do custo relativo, nao so da metrica.
    """
    y = np.asarray(real, dtype=float)
    i50, i90 = _perto(taus, 0.50), _perto(taus, 0.90)

    linhas = []
    for nome, Q in previsoes.items():
        Q = np.asarray(Q, dtype=float)
        reserva = float(np.mean(Q[:, i90] - Q[:, i50]))
        falta = float(np.mean(np.maximum(y - Q[:, i90], 0.0)))
        linhas.append(
            {
                "modelo": nome,
                "reserva_mw": reserva,
                "horas_acima_p90": float(np.mean(y > Q[:, i90])),
                "falta_mwh": falta,
                "custo_reserva": preco_reserva * reserva,
                "custo_falta": preco_falta * falta,
                "custo_total": preco_reserva * reserva + preco_falta * falta,
            }
        )
    return pd.DataFrame(linhas).sort_values("custo_total").round(2).reset_index(drop=True)


def sinal_renda(real: pd.DataFrame, Q, taus, coluna: str = "renda_m2") -> pd.DataFrame:
    """Classifica cada observacao pela posicao face a banda prevista.

    Separa as rendas acima do previsto (`acima`, mercado mais caro do que o
    modelo esperava), dentro da banda, e abaixo (`abaixo`).
    """
    i10, i50, i90 = _perto(taus, 0.10), _perto(taus, 0.50), _perto(taus, 0.90)
    y = real[coluna].to_numpy(dtype=float)

    tabela = real[["geo", "ano", coluna]].reset_index(drop=True).copy()
    tabela["q10"], tabela["q50"], tabela["q90"] = Q[:, i10], Q[:, i50], Q[:, i90]
    tabela["sinal"] = np.where(y > Q[:, i90], "acima", np.where(y < Q[:, i10], "abaixo", "dentro"))
    tabela["desvio"] = tabela[coluna] - tabela["q50"]
    return tabela.round(2)


def previsao(caso: str, modelo: str) -> pd.DataFrame:
    """Le as previsoes guardadas de um modelo (tabela com uma coluna por quantil)."""
    return pd.read_csv(RAIZ / "data" / f"prev_{caso}_{chave_modelo(modelo)}.csv")


def carregar(caso: str) -> dict:
    """Le as tabelas que o main.py guardou (nao precisa de correr modelos)."""
    pasta = RAIZ / "data"
    return {
        "resumo": pd.read_csv(pasta / f"resumo_{caso}.csv"),
        "real": pd.read_csv(pasta / f"real_{caso}.csv"),
    }


# --------------------------------------------------------------------------- #
# decisao de volume: comprar a mais ou a menos, com custos diferentes
# --------------------------------------------------------------------------- #
def tau_otimo(preco_sobra: float = 10.0, preco_falta: float = 300.0) -> float:
    """Quantil que minimiza o custo de comprar a mais ou a menos.

    Com custo linear de cada lado, o minimo esta em
    `preco_falta / (preco_falta + preco_sobra)`. Com 10 e 300 EUR/MWh da 0.968:
    perto do P97, nao da media.
    """
    return preco_falta / (preco_falta + preco_sobra)


def custo_volume(real, Q, taus, preco_sobra: float = 10.0, preco_falta: float = 300.0) -> pd.DataFrame:
    """Custo medio por hora de comprar o quantil `tau`, para todos os taus.

    Comprou demais: paga `preco_sobra` por cada MWh de sobra. Comprou de menos:
    paga `preco_falta` por cada MWh em falta. Uma linha por quantil.
    """
    y = np.asarray(real, dtype=float)
    Q = np.asarray(Q, dtype=float)
    linhas = []
    for i, tau in enumerate(taus):
        q = Q[:, i]
        sobra = float(np.mean(np.maximum(q - y, 0.0)))
        falta = float(np.mean(np.maximum(y - q, 0.0)))
        linhas.append(
            {
                "tau": float(tau),
                "quantidade": float(np.mean(q)),
                "sobra_mwh": sobra,
                "falta_mwh": falta,
                "custo": preco_sobra * sobra + preco_falta * falta,
            }
        )
    return pd.DataFrame(linhas)


def custo_decisao(real, Q, taus, decisao: str = "reserva", preco_sobra: float = 10.0,
                  preco_falta: float = 300.0) -> np.ndarray:
    """Custo por hora de uma decisao, hora a hora (vetor, para comparar e testar).

    `reserva`: paga a margem `Q90 - Q50` e a falta acima do Q90.
    `compra`: paga a sobra abaixo do Q95 e a falta acima do Q95.
    """
    y = np.asarray(real, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if decisao == "reserva":
        i50, i90 = _perto(taus, 0.50), _perto(taus, 0.90)
        return preco_sobra * (Q[:, i90] - Q[:, i50]) + preco_falta * np.maximum(y - Q[:, i90], 0.0)
    if decisao == "compra":
        i95 = _perto(taus, 0.95)
        return preco_sobra * np.maximum(Q[:, i95] - y, 0.0) + preco_falta * np.maximum(y - Q[:, i95], 0.0)
    raise ValueError(f"decisao desconhecida: {decisao}")


def comparar_custo(real, previsoes, taus, dias, decisao: str = "reserva",
                   preco_sobra: float = 10.0, preco_falta: float = 300.0,
                   n_boot: int = 400, seed: int = 0) -> pd.DataFrame:
    """Custo medio por hora de cada modelo e a diferenca para o melhor.

    O intervalo de confianca a 95% vem de um bootstrap por blocos de dias: as horas
    do mesmo dia estao correlacionadas, por isso o sorteio e por dia e nao por hora.
    Se o intervalo inclui zero, os dois modelos nao se distinguem nesta decisao.
    """
    y = np.asarray(real, dtype=float)
    dias = np.asarray(dias)
    custo = {m: custo_decisao(y, Q, taus, decisao, preco_sobra, preco_falta) for m, Q in previsoes.items()}
    melhor = min(custo, key=lambda m: custo[m].mean())
    base = custo[melhor]

    unicos = np.unique(dias)
    posicoes = {d: np.flatnonzero(dias == d) for d in unicos}
    rng = np.random.default_rng(seed)

    linhas = []
    for modelo, c in custo.items():
        if modelo == melhor:
            linhas.append({"modelo": modelo, "custo": c.mean(), "dif": 0.0, "ic_inf": 0.0, "ic_sup": 0.0})
            continue
        dif = []
        for _ in range(n_boot):
            amostra = rng.choice(unicos, len(unicos), replace=True)
            ind = np.concatenate([posicoes[d] for d in amostra])
            dif.append(float(np.mean(c[ind] - base[ind])))
        dif = np.asarray(dif)
        linhas.append(
            {
                "modelo": modelo,
                "custo": c.mean(),
                "dif": dif.mean(),
                "ic_inf": float(np.percentile(dif, 2.5)),
                "ic_sup": float(np.percentile(dif, 97.5)),
            }
        )
    return pd.DataFrame(linhas).sort_values("custo").round(1).reset_index(drop=True)


BLOCOS = {
    "madrugada (0-6h)": tuple(range(0, 7)),
    "manha (7-12h)": tuple(range(7, 13)),
    "tarde (13-17h)": tuple(range(13, 18)),
    "pico (18-21h)": tuple(range(18, 22)),
    "noite (22-23h)": tuple(range(22, 24)),
}


def custo_por_bloco(real, horas, previsoes, taus, preco_sobra: float = 10.0,
                    preco_falta: float = 300.0) -> pd.DataFrame:
    """Custo medio por hora da reserva, separado por bloco horario.

    Mostra onde cada modelo falha: no pico (falta) ou na madrugada (reserva
    desnecessaria). A metrica global esconde esta troca entre as duas pontas.
    """
    y = np.asarray(real, dtype=float)
    horas = np.asarray(horas)
    linhas = []
    for nome_bloco, horas_bloco in BLOCOS.items():
        dentro = np.isin(horas, horas_bloco)
        for modelo, Q in previsoes.items():
            c = custo_decisao(y[dentro], np.asarray(Q)[dentro], taus, "reserva", preco_sobra, preco_falta)
            linhas.append({"bloco": nome_bloco, "modelo": modelo, "custo": float(np.mean(c))})
    return pd.DataFrame(linhas)


def grafico_custo(curvas: dict, preco_sobra: float = 10.0, preco_falta: float = 300.0,
                  nome: str = "energia_custo_volume.png"):
    """Custo medio por hora contra o quantil comprado, com o otimo teorico.

    A curva mostra que a media (tau=0.50) nao e o ponto barato: o minimo esta junto
    ao quantil `tau_otimo`. E a razao pratica para estimar quantis e nao a media.
    """
    fig, eixo = plt.subplots(figsize=(8.5, 4))
    for modelo, curva in curvas.items():
        eixo.plot(curva["tau"], curva["custo"], "o-", ms=3, lw=1.4, label=modelo)

    otimo = tau_otimo(preco_sobra, preco_falta)
    eixo.axvline(otimo, color=CORES["destaque"], ls="--", lw=1.2)
    eixo.annotate(
        f"otimo teorico: tau = {otimo:.3f}",
        xy=(otimo, 0.95),
        xycoords=("data", "axes fraction"),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8,
        color=CORES["destaque"],
    )
    eixo.set_xlabel("quantil comprado")
    eixo.set_ylabel("custo medio por hora (EUR)")
    eixo.set_title("Custo da compra por quantil (sobra 10 EUR/MWh, falta 300 EUR/MWh)")
    eixo.legend(fontsize=8)
    return _guardar(fig, nome)
