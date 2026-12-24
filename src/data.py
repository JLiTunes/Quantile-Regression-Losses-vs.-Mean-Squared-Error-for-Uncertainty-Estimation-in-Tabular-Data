"""Carregamento, criação de variáveis e partição temporal dos três casos.

Os ficheiros em `inputs/` são recortes fixos de dados abertos portugueses:
- Carga: consumo horário nacional (E-REDES, 2023--2026)
- Ruído: LAeq horário de 11 sensores no Porto (CMP, 2024)
- Urgências: atendimentos mensais por ULS (SNS, 2013--2026)
"""
from pathlib import Path

import numpy as np
import pandas as pd

CASES = ("Carga", "Ruído", "Urgências")
INPUTS = Path(__file__).resolve().parent.parent / "inputs"

# Feriados nacionais fixos (mês, dia); os móveis derivam da Páscoa.
FIXED_HOLIDAYS = (
    (1, 1), (4, 25), (5, 1), (6, 10), (8, 15),
    (10, 5), (11, 1), (12, 1), (12, 8), (12, 25),
)

LOAD_COLUMNS = [
    "hora", "dia_semana", "mes", "fim_de_semana", "feriado", "vespera_feriado",
    "hora_sin", "hora_cos", "mes_sin", "mes_cos",
    "mw_lag24", "mw_lag48", "mw_lag168",
    "mw_media_24h", "mw_media_168h", "mw_max_24h", "fracao_bt_lag24",
]


# --------------------------------------------------------------------------- #
# Calendário e atributos da carga elétrica
# --------------------------------------------------------------------------- #
def _easter(year: int) -> pd.Timestamp:
    """Domingo de Páscoa pelo algoritmo de Meeus/Jones/Butcher."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(year, month, day + 1)


def holidays_pt(years) -> set[pd.Timestamp]:
    """Conjunto de feriados nacionais em Portugal continental."""
    dates = set()
    for year in sorted({int(y) for y in years}):
        dates.update(pd.Timestamp(year, m, d) for m, d in FIXED_HOLIDAYS)
        easter = _easter(year)
        # Sexta-feira Santa (−2 dias), Páscoa e Corpo de Deus (+60 dias)
        dates.update({easter, easter - pd.Timedelta(days=2), easter + pd.Timedelta(days=60)})
    return dates


def features_carga(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói variáveis de calendário e histórico estritamente anterior à hora."""
    # `asfreq("h")` preserva lacunas reais na série para que os lags não saltem falhas.
    out = df.sort_values("instante").set_index("instante").asfreq("h").reset_index()
    day = out["instante"].dt.tz_localize(None).dt.normalize()
    hols = holidays_pt(day.dt.year)

    out["fim_de_semana"] = (out["dia_semana"] >= 5).astype(int)
    out["feriado"] = day.isin(hols).astype(int)
    out["vespera_feriado"] = (day + pd.Timedelta(days=1)).isin(hols).astype(int)

    h_ang = 2 * np.pi * out["hora"] / 24
    m_ang = 2 * np.pi * out["mes"] / 12
    out["hora_sin"], out["hora_cos"] = np.sin(h_ang), np.cos(h_ang)
    out["mes_sin"], out["mes_cos"] = np.sin(m_ang), np.cos(m_ang)

    for lag in (24, 48, 168):
        out[f"mw_lag{lag}"] = out["mw"].shift(lag)
    # `shift(1)` garante que a janela móvel nunca inclui a hora a prever.
    out["mw_media_24h"] = out["mw"].shift(1).rolling(24).mean()
    out["mw_media_168h"] = out["mw"].shift(1).rolling(168).mean()
    out["mw_max_24h"] = out["mw"].shift(1).rolling(24).max()
    out["fracao_bt_lag24"] = out["fracao_bt"].shift(24)
    return out.dropna().reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Interface pública: carregamento e partição temporal
# --------------------------------------------------------------------------- #
def load_dataset(case: str) -> tuple[pd.DataFrame, pd.Series]:
    """Devolve `(X, y)` com índice temporal ordenado (hora ou mês do alvo)."""
    if case == "Carga":
        df = pd.read_csv(INPUTS / "carga.csv.gz")
        t = pd.to_datetime(df["instante"], utc=True).dt.tz_convert("Europe/Lisbon")
        df = features_carga(df.assign(
            instante=t, hora=t.dt.hour, dia_semana=t.dt.day_of_week, mes=t.dt.month
        )).set_index("instante")
        return df[LOAD_COLUMNS], df["mw"]

    if case == "Ruído":
        df = pd.read_csv(INPUTS / "ruido.csv.gz", index_col="hour", parse_dates=True)
        return df.drop(columns="laeq"), df["laeq"]

    if case == "Urgências":
        df = pd.read_csv(INPUTS / "urgencias.csv.gz", parse_dates=["mes"])
        df = df[df.groupby("uls")["mes"].transform("size") > 12]
        # Usar uma cópia fixa (`base`) evita que o merge de lag1 remova o mês necessário a lag12.
        base = df[["uls", "mes", "atendimentos"]].copy()
        for k in (1, 12):
            lag = base.assign(mes=base["mes"] + pd.DateOffset(months=k))
            df = df.merge(lag.rename(columns={"atendimentos": f"lag{k}"}),
                          on=["uls", "mes"], validate="one_to_one")
        df = df.assign(
            ano=df["mes"].dt.year,
            mes_ano=df["mes"].dt.month,
            dias=df["mes"].dt.days_in_month,
        ).sort_values(["mes", "uls"]).set_index("mes")
        return df[["ano", "mes_ano", "dias", "lag1", "lag12", "uls"]], df["atendimentos"]

    raise ValueError(f"Caso desconhecido: {case}")


def split(index: pd.DatetimeIndex, case: str) -> tuple[int, int]:
    """Devolve `(fim_treino, fim_calibracao)` sem separar observações do mesmo instante.

    - Carga e Ruído: últimos 25% para teste; últimos 15% do período anterior para calibração.
    - Urgências: treino até 2023, calibração em 2024 e teste a partir de 2025.
    """
    if not index.is_monotonic_increasing or index.hasnans:
        raise ValueError("É necessário um índice temporal ordenado e válido.")
    if case == "Urgências":
        cal, test = index.year.searchsorted([2024, 2025])
        return int(cal), int(test)
    test = int(index.searchsorted(index[int(0.75 * len(index))]))
    cal = int(index.searchsorted(index[int(0.85 * test)]))
    return cal, test
