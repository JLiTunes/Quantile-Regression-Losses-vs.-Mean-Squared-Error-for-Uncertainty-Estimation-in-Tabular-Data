"""Hourly LAeq forecast dataset from Porto Digital's 2024 sensor archive."""

import csv
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

NOISE_URL = (
    "https://dadosabertos.cm-porto.pt/dataset/7b90bcb4-9e19-11f1-84ed-6abdb6d5cf34/"
    "resource/46c8acc0-8b34-4861-b273-4cf2056a8873/download/noiselevel_2024.xlsx"
)
NOISE_CACHE = Path.home() / ".cache" / "porto-quantile-regression" / "noiselevel_2024.xlsx"
MIN_READINGS = 10


def _download_noise_archive():
    NOISE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=NOISE_CACHE.parent, delete=False) as staging_file:
        staged = Path(staging_file.name)
    try:
        with urlopen(NOISE_URL, timeout=60) as response, staged.open("wb") as destination:
            copyfileobj(response, destination)
        with ZipFile(staged) as archive:
            archive.getinfo("xl/workbook.xml")
        staged.replace(NOISE_CACHE)
    finally:
        staged.unlink(missing_ok=True)


def _read_noise_archive(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    columns = ("timestamp", "entity_id", "laeq")
    try:
        for sheet in workbook.worksheets:
            cells = (row[0] for row in sheet.iter_rows(max_col=1, values_only=True))
            records = csv.reader(cell for cell in cells if isinstance(cell, str) and cell.strip())
            header = next(records)
            positions = [header.index(column) for column in columns]
            for record in records:
                yield tuple(record[position] for position in positions)
    finally:
        workbook.close()


def load_porto_noise(path=None):
    """Return features and target at the start of the forecast hour, by sensor."""
    if path is None:
        if not NOISE_CACHE.is_file():
            _download_noise_archive()
        path = NOISE_CACHE
    raw = pd.DataFrame.from_records(_read_noise_archive(path), columns=["time", "sensor", "laeq"])
    raw["time"] = pd.to_datetime(raw["time"], errors="coerce")
    raw["laeq"] = pd.to_numeric(raw["laeq"], errors="coerce")
    raw = raw.loc[raw["time"].dt.year.eq(2024) & raw["sensor"].ne("") & np.isfinite(raw["laeq"])].copy()
    raw = raw.drop_duplicates()
    raw["power"] = 10 ** (raw["laeq"] / 10)
    raw["slot"] = raw["time"].dt.floor("5min")
    slots = raw.groupby(["sensor", "slot"], as_index=False)["power"].mean()
    slots["hour"] = slots["slot"].dt.floor("h")
    hourly = slots.groupby(["sensor", "hour"])["power"].agg(["mean", "size"])
    laeq = (10 * np.log10(hourly.loc[hourly["size"] >= MIN_READINGS, "mean"])).rename("laeq")
    table = laeq.reset_index()
    for lag in (1, 2):
        history = laeq.reset_index(name=f"laeq_lag{lag}")
        history["hour"] += pd.Timedelta(hours=lag)
        table = table.merge(history, on=["sensor", "hour"], validate="one_to_one")

    table = table.sort_values(["hour", "sensor"]).set_index("hour")
    time = table.index
    angle = 2 * np.pi * time.hour / 24
    weekend = (time.day_of_week >= 5).astype(float)
    features = table[["laeq_lag1", "laeq_lag2"]].assign(
        hour_sin=np.sin(angle), hour_cos=np.cos(angle),
        hour_sin2=np.sin(2 * angle), hour_cos2=np.cos(2 * angle),
        weekend=weekend, weekend_sin=weekend * np.sin(angle), weekend_cos=weekend * np.cos(angle),
    )
    sensors = pd.get_dummies(table["sensor"].str.rsplit(":", n=1).str[-1], prefix="sensor", drop_first=True, dtype=float)
    return pd.concat([features, sensors], axis=1), table["laeq"], None
