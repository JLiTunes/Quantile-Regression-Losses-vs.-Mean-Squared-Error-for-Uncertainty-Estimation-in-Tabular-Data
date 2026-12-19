import json
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
try:  # o certificado do INE nao esta no armazem do Windows
    import certifi

    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # pragma: no cover
    _CTX = ssl.create_default_context()

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data"
INPUTS = RAIZ / "inputs"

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
    PASTA.mkdir(exist_ok=True)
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

    PASTA.mkdir(exist_ok=True)
    df = _ine_indicador("0014773", [f"S7A{ano}" for ano in ANOS_INE if ano >= 2020])
    df = df.rename(columns={"valor": "renda_m2"})
    df.to_csv(destino, index=False)
    return df


def vendas_ine(forcar: bool = False) -> pd.DataFrame:
    """Preco mediano de venda, em EUR/m2, por freguesia e ano (2019-2025)."""
    destino = PASTA / "vendas_ine.csv"
    if destino.exists() and not forcar:
        return pd.read_csv(destino, dtype={"geocod": str})

    PASTA.mkdir(exist_ok=True)
    df = _ine_indicador("0012254", [f"S7A{ano}" for ano in ANOS_INE], tipologia="T")
    df = df.drop_duplicates(subset=["periodo", "geocod"]).rename(columns={"valor": "venda_m2"})
    df.to_csv(destino, index=False)
    return df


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


def prepare_inputs():
    """Reconstrói os três recortes compactos a partir dos arquivos originais."""
    from porto_noise import load_porto_noise
    INPUTS.mkdir(exist_ok=True)
    # Os portais podem rever séries antigas. Conservar a edição usada no estudo.
    carga = carga_horaria()
    carga = carga[carga.instante.between("2023-01-01", "2026-12-10 23:00")]
    carga[["instante", "mw", "fracao_bt"]].to_csv(INPUTS / "carga.csv.gz", index=False)
    painel = rendas_ine().merge(vendas_ine()[["periodo", "geocod", "venda_m2"]],
                                on=["periodo", "geocod"], validate="one_to_one")
    painel = painel[painel.geocod.str.startswith("11A13")].dropna()
    painel.to_csv(INPUTS / "rendas.csv.gz", index=False)
    X, y, _ = load_porto_noise()
    X.assign(laeq=y).to_csv(INPUTS / "ruido.csv.gz")


def dataset(case):
    """Cada linha tem como índice a hora ou o ano do alvo."""
    if case == "Carga":
        df = pd.read_csv(INPUTS / "carga.csv.gz")
        t = pd.to_datetime(df.instante, utc=True).dt.tz_convert("Europe/Lisbon")
        df = features_carga(df.assign(instante=t, hora=t.dt.hour, dia_semana=t.dt.day_of_week,
                                      mes=t.dt.month)).set_index("instante")
        return df[COLUNAS_CARGA], df.mw
    if case == "Rendas":
        df = pd.read_csv(INPUTS / "rendas.csv.gz").rename(columns={"periodo": "ano"})
        lag = df[["geocod", "ano", "renda_m2", "venda_m2"]].copy()
        lag["ano"] += 1
        panel = df.merge(lag, on=["geocod", "ano"], suffixes=("", "_lag"),
                         validate="one_to_one").sort_values(["ano", "geocod"])
        panel.index = pd.to_datetime(panel.ano.astype(str), format="%Y")
        # Estimativa contemporânea, condicionada ao preço de venda do próprio ano.
        return panel[["ano", "venda_m2", "venda_m2_lag", "renda_m2_lag", "geocod"]], panel.renda_m2
    if case == "Ruído":
        df = pd.read_csv(INPUTS / "ruido.csv.gz", index_col="hour", parse_dates=True)
        return df.drop(columns="laeq"), df.laeq
    raise ValueError(case)


if __name__ == "__main__":
    prepare_inputs()
