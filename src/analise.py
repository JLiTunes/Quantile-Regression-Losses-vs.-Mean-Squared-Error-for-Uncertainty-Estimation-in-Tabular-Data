"""Análise para o notebook: só o necessário para responder às perguntas da proposta."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from data import split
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
MID = len(TAUS) // 2
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
_cache = {}


def load(key):
    if key not in _cache:
        _cache[key] = DATASETS[key]["loader"]()
    return _cache[key]


def splits(key, n_runs=5):
    """Aleatório: 5 seeds, 70/15/15. Temporal: 5 janelas crescentes, sempre a testar no futuro."""
    X, y, _ = load(key)
    if not DATASETS[key]["temporal"]:
        for seed in range(n_runs):
            yield split(X, y, seed=seed)
        return
    for past, test in TimeSeriesSplit(n_splits=n_runs, test_size=int(0.08 * len(X))).split(X):
        cut = int(0.82 * len(past))  # últimos 18% do passado para validação
        yield [(X.iloc[i], y.iloc[i]) for i in (past[:cut], past[cut:], test)]


def run():
    rows, preds = [], {}
    for key, d in DATASETS.items():
        for i, (train, val, test) in enumerate(splits(key)):
            for mk, (name, *_) in STYLE.items():
                start = time.perf_counter()
                p = fit_and_predict(MODELS[mk], train, val, test)
                secs = time.perf_counter() - start
                y = test[1].to_numpy()
                s = evaluate(y, p)
                err = y - p[:, MID]
                rows.append({"dataset": d["name"], "modelo": name, "run": i, **s,
                             "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
                             "crossing": (np.diff(p, axis=1) < 0).any(axis=1).mean(), "tempo": secs})
                preds[(d["name"], name, i)] = (test[0], y, p)
    return pd.DataFrame(rows), preds


def _md(lines):
    display(Markdown("\n".join(lines)))


def _means(r):
    return r.groupby(["dataset", "modelo"], sort=False).mean(numeric_only=True)


def dataset_table():
    info = {"1": ("valor mediano das casas (×100 000 USD)", "aleatória"),
            "2": ("alugueres de bicicletas por dia", "temporal"),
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


def plot_noise():
    """Resíduos de uma regressão linear: mostram o ruído que os intervalos têm de descrever."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(13, 6), squeeze=False)
    for j, (k, d) in enumerate(DATASETS.items()):
        (X, y), _, _ = next(splits(k))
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


def table(results, dataset):
    """Média ± desvio padrão; ★ marca o melhor modelo de cada coluna (o Dummy não conta)."""
    cols = {"MAE": "MAE ↓", "RMSE": "RMSE ↓", "crps": "CRPS ↓", "picp": "PICP (→ 0.80)", "mean_width": "largura"}
    g = results[results.dataset == dataset].groupby("modelo")[list(cols)]
    m, s = g.mean().loc[ORDER], g.std().loc[ORDER]
    dec = 0 if m.MAE.max() > 100 else 3  # o Bike Sharing está em centenas ou milhares
    out = pd.DataFrame(index=pd.Index(ORDER, name="modelo"))
    for c, label in cols.items():
        d = 3 if c == "picp" else dec
        text = [f"{m.loc[i, c]:.{d}f} ± {s.loc[i, c]:.{d}f}" for i in ORDER]
        if c != "mean_width":  # largura sozinha não diz qual é melhor
            score = m[c].drop("Dummy")
            best = (score - 0.8).abs().idxmin() if c == "picp" else score.idxmin()
            text[ORDER.index(best)] += " ★"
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
            rows.append({"dataset": d, "comparação": f"{qr}  vs  {mse}", "Δ CRPS (%)": round(diff, 1),
                         "splits ganhos por QR": f"{wins}/{n}", "PICP QR": round(picp[qr], 3),
                         "PICP MSE": round(picp[mse], 3), "veredicto (CRPS)": verdict})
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
            rows.append({"dataset": d, "modelo": m, "CRPS original": a["crps"], "CRPS ordenado": b["crps"],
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
        v = h.loc[d]["veredicto (CRPS)"].value_counts()
        out += [f"### {d}",
                f"O menor CRPS é de **{best}** ({t.crps[best]:.3f}; dummy: {dummy:.3f}), com cobertura {t.picp[best]:.2f}. "
                f"Nas quatro comparações diretas, a regressão quantílica é melhor em {v.get('QR melhor', 0)}, "
                f"o MSE em {v.get('MSE melhor', 0)} e não há diferença clara em {v.get('sem diferença clara', 0)}."]
        bad = t[(t.picp - 0.8).abs() > 0.05]
        out.append("Todos os modelos têm cobertura a menos de 5 pontos dos 80%." if bad.empty else
                   "Cobertura a mais de 5 pontos dos 80%: " + ", ".join(f"{i} ({v:.2f})" for i, v in bad.picp.items()) + ".")
        gain = 100 * (t.crps[["QR LightGBM", "MSE LightGBM, σ global", "MSE LightGBM, σ(x)"]].min()
                      / t.crps[["QR linear", "MSE linear, σ global", "MSE linear, σ(x)"]].min() - 1)
        out.append(f"O melhor LightGBM tem CRPS {abs(gain):.1f}% {'inferior (melhor)' if gain < 0 else 'superior (pior)'} "
                   "ao do melhor modelo linear.")
        out.append("")
    out += ["### Verdade conhecida (sintético)",
            f"**{err.index[0]}** é o mais próximo dos quantis verdadeiros (erro {err.iloc[0]:.3f}) e "
            f"**{err.index[-1]}** o mais afastado ({err.iloc[-1]:.3f})."]
    _md(out)

# --------------------------------------------------------------------------- #
# Tabelas e graficos dos dois casos de estudo (E-REDES e INE)
# --------------------------------------------------------------------------- #
# O bloco de cima e a analise dos datasets originais. Este bloco le as tabelas que
# o main.py guarda em `data/` e produz as figuras do relatorio em `figuras/`.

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
