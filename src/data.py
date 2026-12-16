import numpy as np
import pandas as pd
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from scipy.stats import norm, t
from sklearn.datasets import fetch_california_housing

from porto_housing import load_porto_housing
from porto_noise import load_porto_noise

BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def load_california():
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    return X, y, None


def load_bike_sharing(freq="daily"):
    with urlopen(BIKE_URL) as r:
        zf = ZipFile(BytesIO(r.read()))
    df = pd.read_csv(zf.open("day.csv" if freq == "daily" else "hour.csv"))
    y = df["cnt"]
    # casual + registered = cnt (leakage); instant is just a row counter
    X = df.drop(columns=["cnt", "casual", "registered", "instant", "dteday"])
    return X, y, None


def load_synthetic(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 3 + 2 * x + rng.normal(0, 0.5 + 0.4 * x)
    true_q = lambda x, tau: 3 + 2 * x + (0.5 + 0.4 * x) * norm.ppf(tau)
    return pd.DataFrame({"x": x}), pd.Series(y, name="y"), true_q


NOISE_QUANTILE = {
    "gaussian": lambda tau: norm.ppf(tau),
    "skewed": lambda tau: -np.log(1 - tau) - 1,
    "heavy": lambda tau: t.ppf(tau, 3),
}


def load_synthetic_noise(n=2000, noise="gaussian", seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 5))

    def mean_and_scale(X):
        m = 3 + 2 * X[:, 0] + np.sin(2 * np.pi * X[:, 1])
        s = 0.2 + 0.8 * X[:, 0]
        return m, s

    if noise == "gaussian":
        eps = rng.normal(size=n)
    elif noise == "skewed":
        eps = rng.exponential(size=n) - 1
    elif noise == "heavy":
        eps = rng.standard_t(3, size=n)
    else:
        raise ValueError(f"unknown noise: {noise}")

    mu, s = mean_and_scale(X)
    y = mu + s * eps

    def true_q(X, tau):
        mu, s = mean_and_scale(np.asarray(X))
        return mu + s * NOISE_QUANTILE[noise](tau)

    columns = [f"x{i}" for i in range(5)]
    return pd.DataFrame(X, columns=columns), pd.Series(y, name="y"), true_q


LOADERS = {
    "california": load_california,
    "bike": load_bike_sharing,
    "porto_housing": load_porto_housing,
    "porto_noise": load_porto_noise,
    "synthetic": load_synthetic,
}


def temporal_groups(X):
    """Keep observations from the same date together in chronological splits."""
    if not isinstance(X.index, pd.DatetimeIndex):
        return np.arange(len(X))
    if not X.index.is_monotonic_increasing or X.index.hasnans:
        raise ValueError("A temporal dataset must have a sorted, complete date index.")
    return X.index.normalize().factorize()[0]


def split(X, y, temporal=False, seed=42):
    """70/15/15 train/val/test by day for temporal datasets, by row otherwise."""
    if temporal:
        groups = temporal_groups(X)
        dates = np.unique(groups)
        n = len(dates)
        parts = [np.flatnonzero(np.isin(groups, block))
                 for block in np.split(dates, [int(0.7 * n), int(0.85 * n)])]
    else:
        n = len(X)
        order = np.random.default_rng(seed).permutation(n)
        parts = np.split(order, [int(0.7 * n), int(0.85 * n)])
    return [(X.iloc[part], y.iloc[part]) for part in parts]


# --------------------------------------------------------------------------- #
# Casos de estudo deste trabalho: E-REDES (carga) e INE (rendas no Porto)
# --------------------------------------------------------------------------- #
# Fontes:
# - E-REDES, "Consumo Total Nacional" (15 minutos, por nivel de tensao) - CC BY 4.0.
# - INE, 0014773 - renda mediana de novos contratos (EUR/m2), anual, por freguesia.
# - INE, 0012254 - preco mediano de venda (EUR/m2), anual, por freguesia.
#
# Cada descarga fica em `data/` na primeira chamada e e reutilizada depois, para o
# notebook abrir depressa. As descargas precisam de Internet.

import json
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:  # o certificado do INE nao esta no armazem do Windows
    import certifi

    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # pragma: no cover
    _CTX = ssl.create_default_context()

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data"
PASTA.mkdir(exist_ok=True)

EREDES = "https://e-redes.opendatasoft.com/api/explore/v2.1/catalog/datasets"
INE = "https://www.ine.pt/ine/json_indicador/pindica.jsp"
CABECALHOS = {"User-Agent": "projeto-apc-quantis/1.0 (trabalho academico)"}
ANOS_INE = range(2019, 2026)


# --------------------------------------------------------------------------- #
# descarga e cache
# --------------------------------------------------------------------------- #
def _abrir(url: str, timeout: int = 180):
    pedido = urllib.request.Request(url, headers=CABECALHOS)
    for tentativa in range(3):
        try:
            return urllib.request.urlopen(pedido, timeout=timeout, context=_CTX)
        except Exception:
            if tentativa == 2:
                raise
            time.sleep(2 * (tentativa + 1))


def _json(url: str, timeout: int = 180):
    with _abrir(url, timeout) as resposta:
        return json.loads(resposta.read().decode("utf-8", errors="replace"))


def _descarregar(url: str, destino: Path, timeout: int = 600) -> Path:
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    print(f"a descarregar {url.split('/')[-2]} -> {destino.name}")
    temporario = destino.with_suffix(destino.suffix + ".part")
    with _abrir(url, timeout) as resposta, open(temporario, "wb") as ficheiro:
        while True:
            bloco = resposta.read(1 << 20)
            if not bloco:
                break
            ficheiro.write(bloco)
    temporario.replace(destino)
    return destino


# --------------------------------------------------------------------------- #
# E-REDES: consumo total nacional de 15 em 15 minutos
# --------------------------------------------------------------------------- #
def consumo_nacional(forcar: bool = False) -> pd.DataFrame:
    """Carga nacional a 15 minutos, com a energia (kWh) por nivel de tensao."""
    destino = PASTA / "consumo_nacional_15min.csv"
    if forcar and destino.exists():
        destino.unlink()

    _descarregar(f"{EREDES}/consumo-total-nacional/exports/csv?delimiter=%3B", destino)

    df = pd.read_csv(destino, sep=";")
    df["datahora"] = pd.to_datetime(df["datahora"], utc=True).dt.tz_convert("Europe/Lisbon")
    for coluna in ["mat", "at", "mt", "bt", "total"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    df = df.rename(columns={"datahora": "instante"})
    df = df[["instante", "mat", "at", "mt", "bt", "total"]]
    return df.dropna(subset=["total"]).sort_values("instante").reset_index(drop=True)


def carga_horaria(forcar: bool = False) -> pd.DataFrame:
    """Media horaria da carga nacional em MW, mais calendario.

    `kwh` e energia num intervalo de 15 minutos: somar 4 intervalos e a energia da
    hora; dividir por 1000 da MW.
    """
    quinze = consumo_nacional(forcar=forcar)

    carga = quinze.set_index("instante").resample("1h")[["total", "bt"]].sum().dropna()
    carga["mw"] = carga["total"] / 1000.0
    carga["fracao_bt"] = carga["bt"] / carga["total"]

    carga = carga.reset_index()
    carga["hora"] = carga["instante"].dt.hour
    carga["dia_semana"] = carga["instante"].dt.day_of_week
    carga["mes"] = carga["instante"].dt.month

    # so ficam horas com os 4 registos de 15 minutos completos
    completas = quinze.set_index("instante").resample("1h")["total"].count() == 4
    return carga[completas.reindex(carga["instante"]).to_numpy()].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# INE: rendas e precos de venda por freguesia
# --------------------------------------------------------------------------- #
def _ine_indicador(
    varcod: str, periodos: list[str] | None = None, tipologia: str | None = None
) -> pd.DataFrame:
    """Le um indicador do INE e devolve uma tabela longa (periodo, geocod, valor)."""
    parametros = {"op": "2", "varcd": varcod, "lang": "PT"}
    if periodos:
        parametros["Dim1"] = ",".join(periodos)
    if tipologia:
        parametros["Dim3"] = tipologia
    bruto = _json(INE + "?" + urllib.parse.urlencode(parametros))

    bloco = bruto[0]
    if "Dados" not in bloco:
        raise RuntimeError(f"INE {varcod} sem dados: {json.dumps(bloco.get('Sucesso'))[:200]}")

    linhas = []
    for periodo, geografias in bloco["Dados"].items():
        for geo in geografias:
            linhas.append(
                {
                    "periodo": int(periodo) if periodo.isdigit() else None,
                    "geocod": geo.get("geocod"),
                    "geo": geo.get("geodsg"),
                    "valor": pd.to_numeric(geo.get("valor"), errors="coerce"),
                }
            )

    df = pd.DataFrame(linhas)
    return df.dropna(subset=["valor"]).sort_values(["periodo", "geocod"]).reset_index(drop=True)


def rendas_ine(forcar: bool = False) -> pd.DataFrame:
    """Renda mediana de novos contratos, em EUR/m2, por freguesia e ano (2020-2025)."""
    destino = PASTA / "rendas_ine.csv"
    if destino.exists() and not forcar:
        return pd.read_csv(destino, dtype={"geocod": str})

    df = _ine_indicador("0014773", [f"S7A{ano}" for ano in ANOS_INE if ano >= 2020])
    df = df.rename(columns={"valor": "renda_m2"})
    df.to_csv(destino, index=False)
    return df


def vendas_ine(forcar: bool = False) -> pd.DataFrame:
    """Preco mediano de venda, em EUR/m2, por freguesia e ano (2019-2025)."""
    destino = PASTA / "vendas_ine.csv"
    if destino.exists() and not forcar:
        return pd.read_csv(destino, dtype={"geocod": str})

    df = _ine_indicador("0012254", [f"S7A{ano}" for ano in ANOS_INE], tipologia="T")
    df = df.drop_duplicates(subset=["periodo", "geocod"]).rename(columns={"valor": "venda_m2"})
    df.to_csv(destino, index=False)
    return df


def painel_habitacao(apenas_porto: bool = True) -> pd.DataFrame:
    """Junta renda e venda por freguesia e ano (a renda so existe desde 2020)."""
    painel = rendas_ine().merge(
        vendas_ine()[["periodo", "geocod", "venda_m2"]], on=["periodo", "geocod"], how="left"
    )
    if apenas_porto:
        painel = painel[painel["geocod"].str.startswith("11A13")].dropna(subset=["venda_m2"])
    return painel.rename(columns={"periodo": "ano"}).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# variaveis explicativas
# --------------------------------------------------------------------------- #
FIXOS = [(1, 1), (4, 25), (5, 1), (6, 10), (8, 15), (10, 5), (11, 1), (12, 1), (12, 8), (12, 25)]


def _pascoa(ano: int) -> pd.Timestamp:
    """Domingo de Pascoa (algoritmo de Meeus/Jones/Butcher)."""
    a = ano % 19
    b, c = divmod(ano, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes, dia = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(ano, mes, dia + 1)


def feriados(anos) -> set[pd.Timestamp]:
    """Datas feriadas em Portugal continental."""
    datas = set()
    for ano in sorted(set(int(a) for a in anos)):
        datas.update(pd.Timestamp(ano, mes, dia) for mes, dia in FIXOS)
        pascoa = _pascoa(ano)
        datas.update({pascoa, pascoa - pd.Timedelta(days=2), pascoa + pd.Timedelta(days=60)})
    return datas


COLUNAS_CARGA = [
    "hora", "dia_semana", "mes", "fim_de_semana", "feriado", "vespera_feriado",
    "hora_sin", "hora_cos", "mes_sin", "mes_cos",
    "mw_lag24", "mw_lag48", "mw_lag168", "mw_media_24h", "mw_media_168h", "mw_max_24h",
    "fracao_bt_lag24",
]


def features_carga(carga: pd.DataFrame) -> pd.DataFrame:
    """Calendario e historico conhecido antes da hora a prever."""
    df = carga.copy().sort_values("instante").reset_index(drop=True)

    df = df.set_index("instante").asfreq("h").reset_index()
    dia = df["instante"].dt.tz_localize(None).dt.normalize()
    conjunto = feriados(dia.dt.year)
    df["fim_de_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["feriado"] = dia.isin(conjunto).astype(int)
    df["vespera_feriado"] = (dia + pd.Timedelta(days=1)).isin(conjunto).astype(int)

    angulo_hora = 2 * np.pi * df["hora"] / 24
    df["hora_sin"], df["hora_cos"] = np.sin(angulo_hora), np.cos(angulo_hora)
    angulo_mes = 2 * np.pi * df["mes"] / 12
    df["mes_sin"], df["mes_cos"] = np.sin(angulo_mes), np.cos(angulo_mes)

    # historico sempre deslocado: nunca inclui a hora atual
    for lag in (24, 48, 168):
        df[f"mw_lag{lag}"] = df["mw"].shift(lag)
    df["mw_media_24h"] = df["mw"].shift(1).rolling(24).mean()
    df["mw_media_168h"] = df["mw"].shift(1).rolling(168).mean()
    df["mw_max_24h"] = df["mw"].shift(1).rolling(24).max()
    df["fracao_bt_lag24"] = df["fracao_bt"].shift(24)

    return df.dropna().reset_index(drop=True)


COLUNAS_PORTO = ["ano", "ano_rel", "venda_m2", "venda_lag1", "renda_lag1", "geocod"]


def features_porto(painel: pd.DataFrame) -> pd.DataFrame:
    """A renda do ano anterior na mesma freguesia e a variavel mais forte."""
    df = painel.sort_values(["geocod", "ano"]).copy()
    df["renda_lag1"] = df.groupby("geocod")["renda_m2"].shift(1)
    df["venda_lag1"] = df.groupby("geocod")["venda_m2"].shift(1)
    df["ano_rel"] = df["ano"] - df["ano"].min()
    return df.dropna(subset=["renda_lag1", "venda_lag1"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# loaders e corte temporal dos dois casos de estudo
# --------------------------------------------------------------------------- #
def load_carga():
    """Carga horaria nacional: X (variaveis), y (MW) e meta (instante)."""
    df = features_carga(carga_horaria())
    X = df[COLUNAS_CARGA].reset_index(drop=True)
    y = df["mw"].astype(float).reset_index(drop=True)
    meta = df[["instante", "mw"]].reset_index(drop=True)
    return X, y, meta


def load_rendas():
    """Rendas no Porto: X (variaveis), y (EUR/m2) e meta (freguesia e ano)."""
    df = features_porto(painel_habitacao(apenas_porto=True))
    X = df[COLUNAS_PORTO].reset_index(drop=True)
    y = df["renda_m2"].astype(float).reset_index(drop=True)
    meta = df[["geocod", "geo", "ano", "renda_m2", "venda_m2"]].reset_index(drop=True)
    return X, y, meta


# os dois casos de estudo entram no mesmo registo dos datasets originais
LOADERS.update({"carga": load_carga, "rendas": load_rendas})


def split_temporal(X, y, meta=None, seed=42):
    """Divide em treino (85%), calibracao (15%) e teste, nunca ao acaso no tempo.

    O teste sao as ultimas 25% das linhas, ou o ultimo ano quando `meta` tem a
    coluna `ano`. A calibracao sai do fim do treino.
    """
    n = len(X)
    teste = np.zeros(n, dtype=bool)

    if meta is not None and "ano" in meta:
        teste = (meta["ano"] == meta["ano"].max()).to_numpy()
    else:
        corte = int(0.75 * n)
        teste[np.arange(n)[corte:]] = True

    resto = np.flatnonzero(~teste)
    corte = int(0.85 * len(resto))
    treino = np.zeros(n, dtype=bool)
    treino[resto[:corte]] = True
    calibracao = np.zeros(n, dtype=bool)
    calibracao[resto[corte:]] = True

    return [(X[treino], y[treino]), (X[calibracao], y[calibracao]), (X[teste], y[teste])]
